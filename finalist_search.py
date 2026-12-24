"""Opt-in constrained optimization finalist verification and batch checkpointing.

Kept strictly off by default (`ENABLE_FINALIST_CHECK=0`). Activates only when
explicitly enabled and when the task instruction defines a constrained
optimization objective, bypassing fast-path and memo-only review tasks.
Uses only the Python standard library and zero task-specific identifiers.
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any

import engineering_guard

_OBJECTIVE_RE = re.compile(
    r"\b(?:minimi[sz]e|maximi[sz]e|lowest\s+(?:life[- ]cycle\s+|total\s+|present[- ]value\s+|annual\s+)?cost|"
    r"lowest\s+lcc|highest\s+(?:net\s+)?savings|maximum\s+(?:net\s+)?savings|"
    r"minimum\s+(?:weight|mass|cost|loss|power|energy)|"
    r"optimal\s+(?:design|configuration|selection|sizing)|"
    r"most\s+cost[- ]effective|cost[- ]optimal)\b",
    re.IGNORECASE,
)

_CONSTRAINT_RE = re.compile(
    r"\b(?:constraint|constraints|hard\s+check|hard\s+limit|allowable|maximum|minimum|"
    r"must\s+not\s+exceed|shall\s+not\s+exceed|at\s+least|no\s+more\s+than|"
    r"clearance|capacity|allocation|voltage\s+drop|deflection|margin|code\s+limit|"
    r"governing|feasible|compliant|compliance)\b",
    re.IGNORECASE,
)

_MEMO_ONLY_RE = re.compile(
    r"\b(?:(?:disposition|review|acceptance|commissioning|interconnection|compliance|"
    r"inspection|submittal|resubmittal|peer[- ]review|plan[- ]check)\s+"
    r"(?:memo|memorandum|reply|letter|response|notice|determination))\b",
    re.IGNORECASE,
)

FINALIST_SYSTEM_ADDENDUM = """

Constrained optimization finalist protocol (active for optimization objectives):
- Record objective direction (min/max), comparison basis, hard `constraints`, deliverable `rounding` rules, and variable `bounds` in `finalist_checkpoint`.
- Either supply an `eval_script` path (defining `coarse_eval(inputs)` / `independent_eval(rounded_inputs)` or `evaluate(inputs)` returning `{"objective": ..., ...}`) plus `candidates` so `finalist_checkpoint` executes checkpointed batch sweeps, rounded-input finalist recalculation, and bounded 1-batch refinement automatically, or pass evaluated `finalists` with mandatory finite numeric `coarse_objective` and `recomputed_objective` values.
- Before packaging deliverables, verify up to three distinct rounded finalists (best candidate, close neighbor, and distinct feasible configuration) from raw inputs at exact deliverable precision, promoting only a strictly feasible improvement (preferring lower capital cost on ties)."""

FINALIST_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "finalist_checkpoint",
            "description": (
                "Execute or persist checkpointed optimization batch sweeps,"
                " rounded-input finalist recalculations, bounded 1-batch"
                " refinement, and candidate ranking in container scratch storage."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["status", "save"],
                        "default": "save",
                    },
                    "direction": {"type": "string", "enum": ["min", "max"]},
                    "comparison_basis": {"type": "string"},
                    "binding_constraints": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "constraints": {"type": "object"},
                    "rounding": {"type": "object"},
                    "bounds": {"type": "object"},
                    "tiebreak_cost_key": {"type": "string"},
                    "tie_tol": {"type": "number"},
                    "uncertain_quantities": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "completed_batches": {
                        "type": "array",
                        "items": {"type": "integer"},
                    },
                    "candidates": {
                        "type": "array",
                        "items": {"type": "object"},
                    },
                    "eval_script": {"type": "string"},
                    "coarse_fn": {"type": "string"},
                    "independent_fn": {"type": "string"},
                    "batch_size": {"type": "integer"},
                    "eval_budget": {"type": "integer"},
                    "refine_batch_size": {"type": "integer"},
                    "reset_checkpoint": {"type": "boolean"},
                    "finalists": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "config_family": {"type": "string"},
                                "inputs": {"type": "object"},
                                "rounded_inputs": {"type": "object"},
                                "metrics": {"type": "object"},
                                "coarse_objective": {"type": "number"},
                                "recomputed_objective": {"type": "number"},
                                "hard_feasible": {"type": "boolean"},
                                "governing_margin": {"type": "number"},
                                "capital_cost": {"type": "number"},
                            },
                            "required": ["id"],
                            "additionalProperties": False,
                        },
                    },
                    "boundary_improving": {"type": "boolean"},
                    "refinement_ran": {"type": "boolean"},
                    "stop_reason": {"type": "string"},
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    }
]


def is_finalist_tool(name: str) -> bool:
    return name == "finalist_checkpoint"


def is_constrained_optimization_task(instruction: str) -> bool:
    """Detects whether an instruction defines a constrained optimization objective."""
    text = (instruction or "").strip()
    if not text or "do not create any other files" in text.lower():
        return False
    has_obj = bool(_OBJECTIVE_RE.search(text))
    if not has_obj:
        return False
    if _MEMO_ONLY_RE.search(text) and not re.search(
        r"\b(?:minimi[sz]e|maximi[sz]e|life[- ]cycle\s+cost|net\s+savings)\b",
        text,
        re.IGNORECASE,
    ):
        return False
    return bool(_CONSTRAINT_RE.search(text))


@dataclass
class OptimizationProblem:
    direction: str  # "min" or "max"
    comparison_basis: str
    constraints: dict[str, tuple[str, float]]
    rounding: dict[str, int | float] = field(default_factory=dict)
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    tiebreak_cost_key: str = "capital_cost"
    tie_tol: float = 1e-6
    uncertain_quantities: list[str] = field(default_factory=list)


def round_design_inputs(
    inputs: dict[str, Any], rounding: dict[str, int | float]
) -> dict[str, Any]:
    """Rounds numeric design variables to exact deliverable display/schedule precision."""
    out = copy.deepcopy(inputs)
    for key, rule in rounding.items():
        if key not in out or isinstance(out[key], bool) or not isinstance(out[key], (int, float)):
            continue
        val = float(out[key])
        if not math.isfinite(val):
            raise ValueError(f"Cannot round non-finite input {key!r}={val}")
        prec = max(60, abs(int(rule)) + 40 if isinstance(rule, int) else 60)
        try:
            with localcontext() as ctx:
                ctx.prec = prec
                dec_val = Decimal(str(val))
                if isinstance(rule, int):
                    quant = Decimal(f"1e{-rule}")
                    if rule <= 0:
                        out[key] = int(dec_val.quantize(quant, rounding=ROUND_HALF_UP))
                    else:
                        out[key] = float(dec_val.quantize(quant, rounding=ROUND_HALF_UP))
                elif isinstance(rule, float) and math.isfinite(rule) and rule > 0:
                    step_dec = Decimal(str(rule))
                    snapped = (dec_val / step_dec).quantize(
                        Decimal(1), rounding=ROUND_HALF_UP
                    ) * step_dec
                    out[key] = float(snapped)
        except (InvalidOperation, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Cannot round {key!r}={val} with rule {rule!r}: {exc}"
            ) from exc
    return out


def check_feasibility(
    metrics: dict[str, float], constraints: dict[str, tuple[str, float]]
) -> tuple[bool, str, float]:
    """Evaluates hard constraints at full precision; returns (feasible, governing_id, min_signed_margin)."""
    if not constraints:
        return True, "", math.inf
    governing_id = ""
    min_margin = math.inf
    all_ok = True
    for cid, (op, limit) in constraints.items():
        if cid not in metrics or not math.isfinite(float(metrics[cid])):
            return False, cid, -math.inf
        val = float(metrics[cid])
        scale = max(1.0, abs(float(limit)))
        if op == "<=":
            raw_margin = float(limit) - val
            ok = val <= float(limit) + 1e-12
        elif op == "<":
            raw_margin = float(limit) - val
            ok = val < float(limit)
        elif op == ">=":
            raw_margin = val - float(limit)
            ok = val >= float(limit) - 1e-12
        elif op == ">":
            raw_margin = val - float(limit)
            ok = val > float(limit)
        elif op == "==":
            raw_margin = -abs(val - float(limit))
            ok = abs(val - float(limit)) <= 1e-9
        else:
            raise ValueError(f"Unsupported constraint operator: {op}")
        rel_margin = raw_margin / scale
        if not ok:
            all_ok = False
        if rel_margin < min_margin:
            min_margin = rel_margin
            governing_id = cid
    return all_ok, governing_id, min_margin


def check_bounds_feasibility(
    inputs: dict[str, Any], bounds: dict[str, tuple[float, float]]
) -> tuple[bool, str, float]:
    """Validates design variables against declared [lo, hi] bounds."""
    if not bounds:
        return True, "", math.inf
    governing_id = ""
    min_margin = math.inf
    all_ok = True
    for bkey, (lo, hi) in bounds.items():
        gid = f"bounds:{bkey}"
        if lo > hi or bkey not in inputs or not _is_finite_number(inputs[bkey]):
            return False, gid, -math.inf
        val = float(inputs[bkey])
        scale = max(1.0, abs(float(lo)), abs(float(hi)))
        raw_margin = min(val - float(lo), float(hi) - val)
        ok = (float(lo) - 1e-12) <= val <= (float(hi) + 1e-12)
        rel_margin = raw_margin / scale
        if not ok:
            all_ok = False
        if rel_margin < min_margin:
            min_margin = rel_margin
            governing_id = gid
    return all_ok, governing_id, min_margin


def _combined_feasibility(
    metrics: dict[str, float],
    constraints: dict[str, tuple[str, float]],
    inputs: dict[str, Any],
    bounds: dict[str, tuple[float, float]],
) -> tuple[bool, str, float]:
    """Evaluates both metric constraints and input variable bounds."""
    c_ok, c_gov, c_margin = check_feasibility(metrics, constraints)
    b_ok, b_gov, b_margin = check_bounds_feasibility(inputs, bounds)
    all_ok = c_ok and b_ok
    if not c_ok and b_ok:
        return False, c_gov, c_margin
    if not b_ok and c_ok:
        return False, b_gov, b_margin
    if b_margin < c_margin:
        return all_ok, b_gov, b_margin
    return all_ok, c_gov, c_margin


def _primary_objective(record: dict[str, Any], direction: str, obj_field: str) -> float:
    obj = float(record[obj_field])
    return obj if direction == "min" else -obj


def _tiebreak_sort_val(record: dict[str, Any], key: str) -> float:
    val = record.get(key)
    if (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    ):
        return float(val)
    return math.inf


def _extract_tiebreak_cost(
    metrics: dict[str, Any], fallback: dict[str, Any], key: str
) -> float | None:
    for src in (metrics, fallback):
        val = src.get(key)
        if (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
        ):
            return float(val)
    return None


def _pick_best_record(
    records: list[dict[str, Any]],
    direction: str,
    obj_field: str,
    tiebreak_cost_key: str = "capital_cost",
    tie_tol: float = 1e-6,
) -> dict[str, Any] | None:
    """Selects optimal candidate using transitive tie_tol window + lower-cost tiebreak."""
    if not records:
        return None
    best_primary = min(_primary_objective(r, direction, obj_field) for r in records)
    within_tie = [
        r
        for r in records
        if _primary_objective(r, direction, obj_field) <= best_primary + max(0.0, tie_tol) + 1e-12
    ]
    return min(
        within_tie,
        key=lambda r: (
            _tiebreak_sort_val(r, tiebreak_cost_key),
            _primary_objective(r, direction, obj_field),
            str(r.get("id", "")),
        ),
    )


def _rounded_signature(
    record: dict[str, Any], rounding: dict[str, int | float] | None
) -> tuple[str, str]:
    rounded = (
        round_design_inputs(record.get("inputs") or {}, rounding)
        if rounding
        else (record.get("inputs") or {})
    )
    return (
        str(record.get("config_family", "")),
        json.dumps(rounded, sort_keys=True, default=str),
    )


def _json_safe(obj: Any) -> Any:
    """Replaces non-finite floats with None so json.dumps(..., allow_nan=False) always succeeds."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def select_finalists(
    feasible_records: list[dict[str, Any]],
    direction: str,
    tiebreak_cost_key: str = "capital_cost",
    tie_tol: float = 1e-6,
    rounding: dict[str, int | float] | None = None,
    max_finalists: int = 3,
) -> list[dict[str, Any]]:
    """Selects up to `max_finalists` distinct-rounded finalists: best, close neighbor, and distinct family."""
    if not feasible_records:
        return []
    cap_finalists = max(1, int(max_finalists))
    raw_sorted = sorted(
        feasible_records,
        key=lambda r: (
            _primary_objective(r, direction, "coarse_objective"),
            _tiebreak_sort_val(r, tiebreak_cost_key),
            str(r.get("id", "")),
        ),
    )
    # Deduplicate candidates that collapse to the exact same rounded deliverable inputs.
    ranked: list[dict[str, Any]] = []
    seen_sigs: set[tuple[str, str]] = set()
    for rec in raw_sorted:
        sig = _rounded_signature(rec, rounding)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            ranked.append(rec)

    best = _pick_best_record(
        ranked, direction, "coarse_objective", tiebreak_cost_key, tie_tol
    )
    if best is None:
        return []
    remaining = [r for r in ranked if r is not best]
    selected = [best]
    best_family = best.get("config_family", "")

    if len(selected) < cap_finalists:
        for cand in remaining:
            if cand.get("config_family", "") == best_family:
                selected.append(cand)
                break

    if len(selected) < cap_finalists:
        for cand in remaining:
            if cand.get("config_family", "") != best_family and cand not in selected:
                selected.append(cand)
                break

    for cand in remaining:
        if len(selected) >= cap_finalists:
            break
        if cand not in selected:
            selected.append(cand)
    return selected


def _detect_improving_boundary(
    best: dict[str, Any],
    all_coarse: list[dict[str, Any]],
    problem: OptimizationProblem,
) -> tuple[bool, str, float, bool]:
    """Detects whether best feasible candidate sits on an open grid edge or constraint bracket.

    Returns `(improving, var_name, signed_span, is_bracketed)`.
    """
    best_inputs = best.get("inputs") or {}
    best_family = best.get("config_family", "")
    same_family_all = [
        r for r in all_coarse if r.get("config_family", "") == best_family
    ]
    same_family_feas = [
        r for r in same_family_all if r.get("coarse_feasible")
    ] or same_family_all
    var_keys = list(problem.bounds.keys()) or [
        k for k, v in best_inputs.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    for var in var_keys:
        if var not in best_inputs or not isinstance(best_inputs[var], (int, float)):
            continue
        feas_vals = sorted(
            {
                float(r["inputs"][var])
                for r in same_family_feas
                if var in (r.get("inputs") or {})
                and isinstance(r["inputs"][var], (int, float))
            }
        )
        all_vals = sorted(
            {
                float(r["inputs"][var])
                for r in same_family_all
                if var in (r.get("inputs") or {})
                and isinstance(r["inputs"][var], (int, float))
            }
        )
        if len(feas_vals) < 2:
            continue
        bval = float(best_inputs[var])
        dom_lo, dom_hi = problem.bounds.get(var, (-math.inf, math.inf))
        if bval == feas_vals[-1]:
            higher = [v for v in all_vals if v > bval + 1e-12]
            if not best.get("hard_feasible", True):
                return True, var, -abs(feas_vals[-1] - feas_vals[-2]), True
            if higher:
                return True, var, abs(higher[0] - bval), True
            if bval < dom_hi - 1e-9:
                return True, var, abs(feas_vals[-1] - feas_vals[-2]), False
        if bval == feas_vals[0]:
            lower = [v for v in all_vals if v < bval - 1e-12]
            if not best.get("hard_feasible", True):
                return True, var, abs(feas_vals[1] - feas_vals[0]), True
            if lower:
                return True, var, -abs(bval - lower[-1]), True
            if bval > dom_lo + 1e-9:
                return True, var, -abs(feas_vals[1] - feas_vals[0]), False
    return False, "", 0.0, False


def run_checkpointed_finalist_search(
    problem: OptimizationProblem,
    candidates: list[dict[str, Any]],
    coarse_eval_fn: Callable[[dict[str, Any]], dict[str, float]],
    independent_eval_fn: Callable[[dict[str, Any]], dict[str, float]],
    checkpoint_path: Path,
    batch_size: int = 8,
    eval_budget: int = 64,
    refine_batch_size: int = 6,
    refine_generator: Callable[
        [dict[str, Any], list[dict[str, Any]], str, float, int], list[dict[str, Any]]
    ]
    | None = None,
    *,
    on_checkpoint: Callable[[dict[str, Any]], None] | None = None,
    max_finalists: int = 3,
) -> dict[str, Any]:
    """Executes checkpointed batch sweep, rounded-input finalist verification, and bounded 1-batch refinement."""
    if problem.direction not in ("min", "max"):
        raise ValueError("direction must be 'min' or 'max'")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if eval_budget <= 0:
        raise ValueError("eval_budget must be positive")

    state: dict[str, Any] = {
        "completed_batches": [],
        "coarse_records": [],
        "verified_finalists": [],
        "evaluated_count": 0,
        "resumed_batches": 0,
    }
    if checkpoint_path.is_file():
        loaded = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        state["completed_batches"] = list(loaded.get("completed_batches", []))
        state["coarse_records"] = list(loaded.get("coarse_records", []))
        state["verified_finalists"] = list(loaded.get("verified_finalists", []))
        state["evaluated_count"] = int(loaded.get("evaluated_count", 0))
        state["resumed_batches"] = len(state["completed_batches"])

    def save_checkpoint(extra: dict[str, Any] | None = None) -> None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = _json_safe({**state, **(extra or {})})
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(checkpoint_path.parent),
            delete=False,
        ) as tmp:
            json.dump(payload, tmp, indent=2, allow_nan=False)
            tmp_name = tmp.name
        Path(tmp_name).replace(checkpoint_path)
        if on_checkpoint is not None:
            on_checkpoint(payload)

    # Reserve budget for finalist independent checks + optional refinement.
    total_batches = (len(candidates) + batch_size - 1) // batch_size
    completed_set = set(state["completed_batches"])
    seen_coarse_ids = {str(r.get("id", "")) for r in state["coarse_records"]}
    cap_finalists = max(1, int(max_finalists))
    if eval_budget < 2:
        coarse_limit = eval_budget
    else:
        reserve_for_finalists = (
            min(3, max(1, eval_budget // 5))
            if cap_finalists <= 3
            else min(cap_finalists, max(1, eval_budget // 2))
        )
        coarse_limit = max(1, eval_budget - reserve_for_finalists)

    for bidx in range(total_batches):
        if bidx in completed_set:
            continue
        if state["evaluated_count"] >= coarse_limit:
            break
        batch = candidates[bidx * batch_size : (bidx + 1) * batch_size]
        batch_complete = True
        for cand in batch:
            cid = str(cand["id"])
            if cid in seen_coarse_ids:
                continue
            if state["evaluated_count"] >= coarse_limit:
                batch_complete = False
                break
            metrics = coarse_eval_fn(cand["inputs"])
            state["evaluated_count"] += 1
            feasible, gov_id, gov_margin = _combined_feasibility(
                metrics, problem.constraints, cand["inputs"], problem.bounds
            )
            state["coarse_records"].append(
                {
                    "id": cid,
                    "config_family": str(cand.get("config_family", "default")),
                    "inputs": copy.deepcopy(cand["inputs"]),
                    "coarse_objective": float(metrics["objective"]),
                    "capital_cost": _extract_tiebreak_cost(
                        metrics, cand, problem.tiebreak_cost_key
                    ),
                    "coarse_feasible": feasible,
                    "coarse_governing_id": gov_id,
                    "coarse_governing_margin": (
                        gov_margin if math.isfinite(gov_margin) else None
                    ),
                }
            )
            seen_coarse_ids.add(cid)
            save_checkpoint()
        if batch_complete:
            state["completed_batches"].append(bidx)
            completed_set.add(bidx)
            save_checkpoint()
        if not batch_complete:
            break

    feasible_coarse = [
        r for r in state["coarse_records"] if r.get("coarse_feasible")
    ]
    finalist_pool = feasible_coarse if feasible_coarse else state["coarse_records"]
    finalists = select_finalists(
        finalist_pool,
        problem.direction,
        problem.tiebreak_cost_key,
        problem.tie_tol,
        rounding=problem.rounding,
        max_finalists=cap_finalists,
    )

    verified_finalists: list[dict[str, Any]] = state["verified_finalists"]
    checked_sigs = {
        _rounded_signature(v, problem.rounding) for v in verified_finalists
    }
    for fin in finalists:
        sig = _rounded_signature(fin, problem.rounding)
        if sig in checked_sigs:
            continue
        if state["evaluated_count"] >= eval_budget:
            break
        rounded_in = round_design_inputs(fin["inputs"], problem.rounding)
        ind_metrics = independent_eval_fn(rounded_in)
        state["evaluated_count"] += 1
        hard_ok, gov_id, gov_margin = _combined_feasibility(
            ind_metrics, problem.constraints, rounded_in, problem.bounds
        )
        public_metrics = {
            str(mk): float(mv)
            for mk, mv in ind_metrics.items()
            if not str(mk).startswith("_") and _is_finite_number(mv)
        }
        verified_finalists.append(
            {
                **fin,
                "rounded_inputs": rounded_in,
                "metrics": public_metrics,
                "recomputed_objective": float(ind_metrics["objective"]),
                "capital_cost": _extract_tiebreak_cost(
                    ind_metrics, fin, problem.tiebreak_cost_key
                ),
                "hard_feasible": hard_ok,
                "governing_id": gov_id,
                "governing_margin": (
                    gov_margin if math.isfinite(gov_margin) else None
                ),
                "stage": "finalist_recheck",
            }
        )
        checked_sigs.add(sig)
        save_checkpoint()

    feasible_verified = [f for f in verified_finalists if f["hard_feasible"]]
    # If all 3 initial rounded finalists failed feasibility, check remaining distinct rounded coarse candidates.
    if not feasible_verified and state["evaluated_count"] < eval_budget:
        fallback_sorted = sorted(
            finalist_pool,
            key=lambda r: _primary_objective(r, problem.direction, "coarse_objective"),
        )
        for cand in fallback_sorted:
            if state["evaluated_count"] >= eval_budget:
                break
            sig = _rounded_signature(cand, problem.rounding)
            if sig in checked_sigs:
                continue
            rounded_in = round_design_inputs(cand["inputs"], problem.rounding)
            ind_metrics = independent_eval_fn(rounded_in)
            state["evaluated_count"] += 1
            hard_ok, gov_id, gov_margin = _combined_feasibility(
                ind_metrics, problem.constraints, rounded_in, problem.bounds
            )
            public_metrics = {
                str(mk): float(mv)
                for mk, mv in ind_metrics.items()
                if not str(mk).startswith("_") and _is_finite_number(mv)
            }
            entry = {
                **cand,
                "rounded_inputs": rounded_in,
                "metrics": public_metrics,
                "recomputed_objective": float(ind_metrics["objective"]),
                "capital_cost": _extract_tiebreak_cost(
                    ind_metrics, cand, problem.tiebreak_cost_key
                ),
                "hard_feasible": hard_ok,
                "governing_id": gov_id,
                "governing_margin": (
                    gov_margin if math.isfinite(gov_margin) else None
                ),
                "stage": "finalist_fallback",
            }
            verified_finalists.append(entry)
            checked_sigs.add(sig)
            save_checkpoint()
            if hard_ok:
                feasible_verified.append(entry)
                break

    coarse_ranked_feas = sorted(
        feasible_verified,
        key=lambda r: _primary_objective(r, problem.direction, "coarse_objective"),
    )
    if len(coarse_ranked_feas) >= 2:
        modeled_advantage = abs(
            coarse_ranked_feas[0]["coarse_objective"]
            - coarse_ranked_feas[1]["coarse_objective"]
        )
    elif len(verified_finalists) >= 2:
        by_coarse = sorted(
            verified_finalists,
            key=lambda r: _primary_objective(r, problem.direction, "coarse_objective"),
        )
        modeled_advantage = abs(
            by_coarse[0]["coarse_objective"] - by_coarse[1]["coarse_objective"]
        )
    else:
        modeled_advantage = math.inf

    recalc_discrepancy = max(
        (
            abs(f["coarse_objective"] - f["recomputed_objective"])
            for f in verified_finalists
        ),
        default=0.0,
    )
    anchor_cand = (
        _pick_best_record(
            feasible_verified,
            problem.direction,
            "recomputed_objective",
            problem.tiebreak_cost_key,
            problem.tie_tol,
        )
        if feasible_verified
        else (verified_finalists[0] if verified_finalists else None)
    )
    rank_changed = bool(
        anchor_cand is not None
        and coarse_ranked_feas
        and anchor_cand["id"] != coarse_ranked_feas[0]["id"]
    )

    boundary_improving, boundary_var, boundary_step, is_bracketed = (
        _detect_improving_boundary(anchor_cand, state["coarse_records"], problem)
        if anchor_cand is not None
        else (False, "", 0.0, False)
    )

    remaining = eval_budget - state["evaluated_count"]
    should_refine = (
        anchor_cand is not None
        and remaining > 0
        and (
            modeled_advantage < recalc_discrepancy
            or rank_changed
            or boundary_improving
            or not feasible_verified
        )
    )

    refinement_ran = False
    stop_reason = "advantage_exceeds_discrepancy_and_interior"
    if anchor_cand is None:
        stop_reason = (
            "budget_exhausted_before_finalist_verification"
            if state["coarse_records"]
            else "no_candidates_evaluated"
        )
    elif not should_refine:
        stop_reason = (
            "budget_exhausted_before_refinement"
            if (modeled_advantage < recalc_discrepancy or boundary_improving or rank_changed)
            else "advantage_exceeds_discrepancy_and_interior"
        )
    else:
        limit_ref = min(refine_batch_size, remaining)
        ref_cands: list[dict[str, Any]] = []
        if refine_generator is not None:
            ref_cands = refine_generator(
                anchor_cand,
                verified_finalists,
                boundary_var,
                boundary_step,
                limit_ref,
            )[:limit_ref]
        elif boundary_var:
            dom_lo, dom_hi = problem.bounds.get(boundary_var, (-math.inf, math.inf))
            base_val = float(anchor_cand["inputs"][boundary_var])
            delta = boundary_step if boundary_step != 0 else 1.0
            for k in range(1, limit_ref + 1):
                # Subdivide [base, infeasible_neighbor] when bracketed; step outward by half-steps when open.
                mult = (k / float(limit_ref)) if is_bracketed else (k / 2.0)
                probe_val = min(dom_hi, max(dom_lo, base_val + delta * mult))
                new_in = copy.deepcopy(anchor_cand["inputs"])
                new_in[boundary_var] = probe_val
                ref_cands.append(
                    {
                        "id": f"{anchor_cand['id']}_ref{k}",
                        "config_family": anchor_cand.get("config_family", "default"),
                        "inputs": new_in,
                    }
                )
        if ref_cands:
            refinement_ran = True
            for rc in ref_cands:
                if state["evaluated_count"] >= eval_budget:
                    break
                sig = _rounded_signature(rc, problem.rounding)
                if sig in checked_sigs:
                    continue
                rounded_in = round_design_inputs(rc["inputs"], problem.rounding)
                ind_metrics = independent_eval_fn(rounded_in)
                state["evaluated_count"] += 1
                hard_ok, gov_id, gov_margin = _combined_feasibility(
                    ind_metrics, problem.constraints, rounded_in, problem.bounds
                )
                public_metrics = {
                    str(mk): float(mv)
                    for mk, mv in ind_metrics.items()
                    if not str(mk).startswith("_") and _is_finite_number(mv)
                }
                entry = {
                    "id": str(rc["id"]),
                    "config_family": str(rc.get("config_family", "default")),
                    "inputs": copy.deepcopy(rc["inputs"]),
                    "rounded_inputs": rounded_in,
                    "metrics": public_metrics,
                    "coarse_objective": float(ind_metrics["objective"]),
                    "recomputed_objective": float(ind_metrics["objective"]),
                    "capital_cost": _extract_tiebreak_cost(
                        ind_metrics, rc, problem.tiebreak_cost_key
                    ),
                    "hard_feasible": hard_ok,
                    "governing_id": gov_id,
                    "governing_margin": (
                        gov_margin if math.isfinite(gov_margin) else None
                    ),
                    "stage": "bounded_refinement",
                }
                verified_finalists.append(entry)
                checked_sigs.add(sig)
                save_checkpoint()
                if hard_ok:
                    feasible_verified.append(entry)
            stop_reason = "bounded_refinement_complete"
        else:
            stop_reason = "no_refinement_neighbors_generated"

    state["verified_finalists"] = verified_finalists
    winner = _pick_best_record(
        feasible_verified,
        problem.direction,
        "recomputed_objective",
        problem.tiebreak_cost_key,
        problem.tie_tol,
    )

    telemetry = {
        "stop_reason": stop_reason,
        "evaluated_count": state["evaluated_count"],
        "resumed_batches": state["resumed_batches"],
        "completed_batches": len(state["completed_batches"]),
        "finalists_checked": len(verified_finalists),
        "refinement_ran": refinement_ran,
        "modeled_advantage": (
            modeled_advantage if math.isfinite(modeled_advantage) else None
        ),
        "recalc_discrepancy": recalc_discrepancy,
        "boundary_improving": boundary_improving,
        "hard_feasible": winner is not None,
        "promoted_stage": winner["stage"] if winner else "none",
    }
    save_checkpoint({"telemetry": telemetry})
    return {
        "ok": winner is not None,
        "winner": winner,
        "finalists": verified_finalists,
        "telemetry": telemetry,
    }


def _is_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


_OP_ALIASES: dict[str, str] = {
    "<=": "<=",
    "\u2264": "<=",
    "=<": "<=",
    "le": "<=",
    "lte": "<=",
    "max": "<=",
    "at_most": "<=",
    ">=": ">=",
    "\u2265": ">=",
    "=>": ">=",
    "ge": ">=",
    "gte": ">=",
    "min": ">=",
    "at_least": ">=",
    "<": "<",
    "lt": "<",
    ">": ">",
    "gt": ">",
    "==": "==",
    "=": "==",
    "eq": "==",
}
_CONSTRAINT_VAL_KEYS = ("limit", "value", "bound", "threshold", "rhs", "target")


def _normalize_constraint_op(raw_op: Any) -> str | None:
    if not isinstance(raw_op, str):
        return None
    return _OP_ALIASES.get(raw_op.strip().lower())


def _parse_one_constraint_spec(spec: Any) -> tuple[str, float] | None:
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        op = _normalize_constraint_op(spec[0])
        if op is not None and _is_finite_number(spec[1]):
            return (op, float(spec[1]))
        return None
    if isinstance(spec, dict):
        if "op" in spec:
            op = _normalize_constraint_op(spec["op"])
            if op is None:
                return None
            for vkey in _CONSTRAINT_VAL_KEYS:
                if vkey in spec and _is_finite_number(spec[vkey]):
                    return (op, float(spec[vkey]))
            return None
        if len(spec) == 1:
            ((k, v),) = spec.items()
            op = _normalize_constraint_op(str(k))
            if op is not None and _is_finite_number(v):
                return (op, float(v))
        return None
    if isinstance(spec, str):
        m = re.match(
            r"^\s*(<=|>=|==|=|<|>|\u2264|\u2265|=<|=>)\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$",
            spec,
        )
        if m:
            op = _normalize_constraint_op(m.group(1))
            val = float(m.group(2))
            if op is not None and math.isfinite(val):
                return (op, val)
    return None


def _validate_constraints_arg(raw: Any) -> tuple[dict[str, tuple[str, float]], list[str]]:
    if raw is None:
        return {}, []
    if not isinstance(raw, dict):
        return {}, ["constraints must be a JSON object mapping metric names to bounds"]
    out: dict[str, tuple[str, float]] = {}
    errors: list[str] = []
    for cid, spec in raw.items():
        parsed = _parse_one_constraint_spec(spec)
        if parsed is None:
            errors.append(f"invalid constraint specification for {str(cid)!r}: {spec!r}")
        else:
            out[str(cid)] = parsed
    return out, errors


def _parse_constraints_arg(raw: Any) -> dict[str, tuple[str, float]]:
    parsed, _ = _validate_constraints_arg(raw)
    return parsed


def _parse_rounding_arg(raw: Any) -> dict[str, int | float]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, int | float] = {}
    for key, val in raw.items():
        if isinstance(val, bool):
            continue
        if isinstance(val, int):
            out[str(key)] = int(val)
        elif isinstance(val, float) and math.isfinite(val):
            out[str(key)] = float(val)
    return out


def _validate_bounds_arg(raw: Any) -> tuple[dict[str, tuple[float, float]], list[str]]:
    if raw is None:
        return {}, []
    if not isinstance(raw, dict):
        return {}, ["bounds must be a JSON object mapping variable names to [lo, hi] pairs"]
    out: dict[str, tuple[float, float]] = {}
    errors: list[str] = []
    for key, val in raw.items():
        lo_hi: tuple[float, float] | None = None
        if (
            isinstance(val, (list, tuple))
            and len(val) == 2
            and _is_finite_number(val[0])
            and _is_finite_number(val[1])
        ):
            lo_hi = (float(val[0]), float(val[1]))
        elif isinstance(val, dict):
            for lk, hk in (("min", "max"), ("lo", "hi"), ("lower", "upper")):
                if _is_finite_number(val.get(lk)) and _is_finite_number(val.get(hk)):
                    lo_hi = (float(val[lk]), float(val[hk]))
                    break
        if lo_hi is None or lo_hi[0] > lo_hi[1]:
            errors.append(f"invalid bounds for {str(key)!r}: {val!r}")
        else:
            out[str(key)] = lo_hi
    return out, errors


def _parse_bounds_arg(raw: Any) -> dict[str, tuple[float, float]]:
    parsed, _ = _validate_bounds_arg(raw)
    return parsed


def _finalist_io_op(root, payload):
    import hashlib
    import json
    import math
    import tempfile
    from pathlib import Path

    def clean(obj):
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {str(k): clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [clean(v) for v in obj]
        return obj

    def hash_script(raw_script, workdir):
        if not raw_script:
            return ""
        cwd = Path.cwd()
        if workdir == "/app" and raw_script.startswith("/app/"):
            spath = cwd / raw_script[5:]
        else:
            p = Path(raw_script)
            spath = p if p.is_absolute() else (cwd / p)
        if not spath.is_file():
            return "missing"
        with spath.open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()

    state_path = root / "finalist_state.json"
    ckpt_path = root / "finalist_search_ckpt.json"
    op = payload.get("op", "read")
    if op == "read":
        state_doc = {}
        ckpt_doc = None
        if state_path.is_file():
            try:
                state_doc = json.loads(state_path.read_text(encoding="utf-8"))
            except ValueError:
                state_doc = {}
        if ckpt_path.is_file():
            try:
                ckpt_doc = json.loads(ckpt_path.read_text(encoding="utf-8"))
            except ValueError:
                ckpt_doc = None
        script_target = str(
            payload.get("script_path")
            or (state_doc.get("eval_script") if isinstance(state_doc, dict) else "")
            or ""
        ).strip()
        script_sha = hash_script(script_target, str(payload.get("workdir") or ""))
        return {
            "ok": True,
            "state": state_doc,
            "ckpt": ckpt_doc,
            "script_sha256": script_sha,
        }

    with tempfile.TemporaryDirectory(dir=root) as staging:
        if "ckpt" in payload and payload["ckpt"] is not None:
            p_ckpt = Path(staging) / "finalist_search_ckpt.json"
            p_ckpt.write_text(
                json.dumps(clean(payload["ckpt"]), ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            p_ckpt.replace(ckpt_path)
        elif payload.get("clear_ckpt") and ckpt_path.exists():
            ckpt_path.unlink(missing_ok=True)
        if "state" in payload and payload["state"] is not None:
            p_state = Path(staging) / "finalist_state.json"
            p_state.write_text(
                json.dumps(clean(payload["state"]), ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            p_state.replace(state_path)
    return {"ok": True}


def _finalist_eval_op(_root, payload):
    import importlib.util
    import math
    from pathlib import Path

    raw_script = str(payload["script_path"])
    workdir = str(payload.get("workdir") or "")
    cwd = Path.cwd()
    if workdir == "/app" and raw_script.startswith("/app/"):
        spath = cwd / raw_script[5:]
    else:
        p = Path(raw_script)
        spath = p if p.is_absolute() else (cwd / p)
    if not spath.is_file():
        raise ValueError(f"eval_script not found: {raw_script}")
    spec = importlib.util.spec_from_file_location("_ple_finalist_eval", str(spath))
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load eval_script: {raw_script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn_name = str(payload.get("fn_name") or "")
    fn = getattr(mod, fn_name, None) or getattr(mod, "evaluate", None)
    if not callable(fn):
        raise TypeError(f"No callable {fn_name!r} or 'evaluate' in {raw_script}")
    raw_out = fn(payload.get("inputs") or {})
    if not isinstance(raw_out, dict):
        raise TypeError("Evaluation function must return a dict")
    if "objective" not in raw_out:
        raise ValueError("Evaluation function must return a dict containing 'objective'")
    metrics = {}
    for k, v in raw_out.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            metrics[str(k)] = float(v)
    if "objective" not in metrics:
        raise ValueError("Evaluation function returned non-finite 'objective'")
    return {"ok": True, "metrics": metrics}


async def handle_finalist_tool(
    session: Any, state: engineering_guard.GuardState, args: dict[str, Any]
) -> str:
    """Executes `finalist_checkpoint` via `run_checkpointed_finalist_search`."""
    io_read = await engineering_guard._execute(
        session,
        state,
        _finalist_io_op,
        ledger={
            "op": "read",
            "script_path": str(args.get("eval_script") or ""),
            "workdir": state.workdir,
        },
    )
    current = io_read.get("state") if isinstance(io_read.get("state"), dict) else {}
    prior_ckpt = io_read.get("ckpt") if isinstance(io_read.get("ckpt"), dict) else None
    script_sha256 = str(io_read.get("script_sha256") or "")
    if args.get("action") == "status":
        return json.dumps(
            _json_safe({"ok": True, "state": current}),
            ensure_ascii=False,
            allow_nan=False,
        )

    merged = {
        **current,
        **{k: v for k, v in args.items() if k not in ("action", "reset_checkpoint")},
    }
    direction = str(merged.get("direction") or "min").lower()
    if direction not in ("min", "max"):
        return json.dumps(
            {"ok": False, "error": f"Invalid direction: {direction!r}"},
            ensure_ascii=False,
            allow_nan=False,
        )

    comparison_basis = str(merged.get("comparison_basis") or "objective")
    tiebreak_cost_key = str(merged.get("tiebreak_cost_key") or "capital_cost")
    tie_tol = float(merged["tie_tol"]) if _is_finite_number(merged.get("tie_tol")) else 1e-6
    uncertain = [str(x) for x in (merged.get("uncertain_quantities") or [])]
    explicit_constraints, constraint_errors = _validate_constraints_arg(
        merged.get("constraints")
    )
    rounding = _parse_rounding_arg(merged.get("rounding"))
    bounds, bound_errors = _validate_bounds_arg(merged.get("bounds"))
    spec_errors = constraint_errors + bound_errors
    if spec_errors:
        return json.dumps(
            {
                "ok": False,
                "winner": None,
                "finalists": [],
                "error": "; ".join(spec_errors),
            },
            ensure_ascii=False,
            allow_nan=False,
        )
    if "finalists" in args and "eval_script" not in args:
        eval_script = ""
    else:
        eval_script = str(
            args.get("eval_script")
            if "eval_script" in args
            else (merged.get("eval_script") or "")
        ).strip()
    rejected_candidates: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        local_ckpt = Path(tmpdir) / "finalist_ckpt.json"

        if eval_script:
            raw_cands = args.get("candidates")
            if not isinstance(raw_cands, list) or not raw_cands:
                raw_cands = merged.get("candidates") or []
            search_cands: list[dict[str, Any]] = []
            for idx, item in enumerate(raw_cands):
                if not isinstance(item, dict):
                    rejected_candidates.append({"id": f"#{idx}", "reason": "not_an_object"})
                    continue
                cid = str(item.get("id") or "").strip()
                if not cid:
                    rejected_candidates.append({"id": f"#{idx}", "reason": "missing_id"})
                    continue
                search_cands.append(
                    {
                        "id": cid,
                        "config_family": str(item.get("config_family") or "default"),
                        "inputs": copy.deepcopy(
                            item.get("inputs") if isinstance(item.get("inputs"), dict) else {}
                        ),
                    }
                )

            problem = OptimizationProblem(
                direction=direction,
                comparison_basis=comparison_basis,
                constraints=explicit_constraints,
                rounding=rounding,
                bounds=bounds,
                tiebreak_cost_key=tiebreak_cost_key,
                tie_tol=tie_tol,
                uncertain_quantities=uncertain,
            )
            raw_bs = merged.get("batch_size")
            batch_size = (
                max(1, int(raw_bs))
                if isinstance(raw_bs, (int, float)) and not isinstance(raw_bs, bool)
                else 8
            )
            raw_eb = merged.get("eval_budget")
            eval_budget = (
                max(1, int(raw_eb))
                if isinstance(raw_eb, (int, float)) and not isinstance(raw_eb, bool)
                else 64
            )
            raw_rbs = merged.get("refine_batch_size")
            refine_batch_size = (
                max(0, int(raw_rbs))
                if isinstance(raw_rbs, (int, float)) and not isinstance(raw_rbs, bool)
                else 6
            )
            coarse_fn_name = str(merged.get("coarse_fn") or "coarse_eval")
            indep_fn_name = str(merged.get("independent_fn") or "independent_eval")

            sig_key = json.dumps(
                {
                    "eval_script": eval_script,
                    "script_sha256": script_sha256,
                    "coarse_fn": coarse_fn_name,
                    "independent_fn": indep_fn_name,
                    "direction": direction,
                    "batch_size": batch_size,
                    "candidates": search_cands,
                    "constraints": explicit_constraints,
                    "rounding": rounding,
                    "bounds": bounds,
                },
                sort_keys=True,
                default=str,
            )
            if (
                not args.get("reset_checkpoint")
                and prior_ckpt is not None
                and prior_ckpt.get("signature") == sig_key
                and isinstance(prior_ckpt.get("payload"), dict)
            ):
                local_ckpt.write_text(
                    json.dumps(_json_safe(prior_ckpt["payload"]), allow_nan=False),
                    encoding="utf-8",
                )

            loop = asyncio.get_running_loop()

            async def _eval_in_container(
                fn_name: str, inp: dict[str, Any]
            ) -> dict[str, float]:
                res = await engineering_guard._execute(
                    session,
                    state,
                    _finalist_eval_op,
                    ledger={
                        "script_path": eval_script,
                        "fn_name": fn_name,
                        "inputs": inp,
                        "workdir": state.workdir,
                    },
                )
                if not res.get("ok"):
                    reason = str(res.get("reason") or "Container evaluation failed")
                    if "timed out" in reason.lower() or "timeouterror" in reason.lower():
                        raise TimeoutError(reason)
                    raise RuntimeError(reason)
                return dict(res["metrics"])

            async def _persist_ckpt(ckpt_payload: dict[str, Any]) -> None:
                await engineering_guard._execute(
                    session,
                    state,
                    _finalist_io_op,
                    ledger={
                        "op": "write_ckpt",
                        "ckpt": {"signature": sig_key, "payload": ckpt_payload},
                    },
                )

            def _sync_coarse(inp: dict[str, Any]) -> dict[str, float]:
                return asyncio.run_coroutine_threadsafe(
                    _eval_in_container(coarse_fn_name, inp), loop
                ).result()

            def _sync_indep(inp: dict[str, Any]) -> dict[str, float]:
                return asyncio.run_coroutine_threadsafe(
                    _eval_in_container(indep_fn_name, inp), loop
                ).result()

            def _sync_on_ckpt(ckpt_payload: dict[str, Any]) -> None:
                asyncio.run_coroutine_threadsafe(
                    _persist_ckpt(ckpt_payload), loop
                ).result()

            try:
                search_res = await asyncio.to_thread(
                    run_checkpointed_finalist_search,
                    problem,
                    search_cands,
                    _sync_coarse,
                    _sync_indep,
                    local_ckpt,
                    batch_size,
                    eval_budget,
                    refine_batch_size,
                    on_checkpoint=_sync_on_ckpt,
                )
            except TimeoutError as exc:
                saved_ckpt = (
                    json.loads(local_ckpt.read_text(encoding="utf-8"))
                    if local_ckpt.is_file()
                    else {}
                )
                merged["completed_batches"] = list(
                    saved_ckpt.get("completed_batches") or []
                )
                merged["stop_reason"] = "interrupted_timeout"
                await engineering_guard._execute(
                    session,
                    state,
                    _finalist_io_op,
                    ledger={
                        "op": "write_state",
                        "state": merged,
                        "ckpt": (
                            {"signature": sig_key, "payload": saved_ckpt}
                            if saved_ckpt
                            else None
                        ),
                    },
                )
                return json.dumps(
                    _json_safe(
                        {
                            "ok": False,
                            "interrupted": True,
                            "error": str(exc),
                            "completed_batches": merged["completed_batches"],
                        }
                    ),
                    ensure_ascii=False,
                    allow_nan=False,
                )
            latest_ckpt_obj: dict[str, Any] | None = {
                "signature": sig_key,
                "payload": (
                    json.loads(local_ckpt.read_text(encoding="utf-8"))
                    if local_ckpt.is_file()
                    else {}
                ),
            }
            had_candidates_supplied = bool(raw_cands)
        else:
            raw_records = (
                args["finalists"]
                if "finalists" in args and isinstance(args["finalists"], list)
                else (
                    args["candidates"]
                    if "candidates" in args and isinstance(args["candidates"], list)
                    else (merged.get("finalists") or [])
                )
            )
            valid_records: list[dict[str, Any]] = []
            for idx, rec in enumerate(raw_records):
                if not isinstance(rec, dict):
                    rejected_candidates.append({"id": f"#{idx}", "reason": "not_an_object"})
                    continue
                cid = str(rec.get("id") or "").strip()
                if not cid:
                    rejected_candidates.append({"id": f"#{idx}", "reason": "missing_id"})
                    continue
                has_recomp = _is_finite_number(rec.get("recomputed_objective"))
                has_coarse = _is_finite_number(rec.get("coarse_objective"))
                if not has_recomp and not has_coarse:
                    rejected_candidates.append(
                        {"id": cid, "reason": "missing_evaluated_objective"}
                    )
                    continue
                if not has_recomp:
                    rejected_candidates.append(
                        {"id": cid, "reason": "missing_recomputed_objective"}
                    )
                    continue
                if not has_coarse:
                    rejected_candidates.append(
                        {"id": cid, "reason": "missing_coarse_objective"}
                    )
                    continue
                rec_metrics_src = (
                    rec.get("metrics") if isinstance(rec.get("metrics"), dict) else {}
                )
                extra_metrics = {
                    str(mk): float(mv)
                    for mk, mv in rec_metrics_src.items()
                    if _is_finite_number(mv)
                }
                for ck in explicit_constraints:
                    if ck not in extra_metrics and _is_finite_number(rec.get(ck)):
                        extra_metrics[ck] = float(rec[ck])
                if explicit_constraints:
                    missing_cks = sorted(
                        ck for ck in explicit_constraints if ck not in extra_metrics
                    )
                    if missing_cks:
                        rejected_candidates.append(
                            {
                                "id": cid,
                                "reason": f"missing_constraint_metrics:{','.join(missing_cks)}",
                            }
                        )
                        continue
                raw_inp_cand = (
                    rec["rounded_inputs"]
                    if isinstance(rec.get("rounded_inputs"), dict)
                    else (rec["inputs"] if isinstance(rec.get("inputs"), dict) else {})
                )
                clean_bound_inp = copy.deepcopy(raw_inp_cand)
                for bk in bounds:
                    if bk not in clean_bound_inp:
                        if bk in extra_metrics:
                            clean_bound_inp[bk] = extra_metrics[bk]
                        elif _is_finite_number(rec.get(bk)):
                            clean_bound_inp[bk] = float(rec[bk])
                if bounds:
                    missing_bks = sorted(bk for bk in bounds if bk not in clean_bound_inp)
                    if missing_bks:
                        rejected_candidates.append(
                            {
                                "id": cid,
                                "reason": f"missing_bound_inputs:{','.join(missing_bks)}",
                            }
                        )
                        continue
                valid_records.append(
                    {
                        **rec,
                        "_validated_metrics": extra_metrics,
                        "_validated_inputs": clean_bound_inp,
                    }
                )

            problem = OptimizationProblem(
                direction=direction,
                comparison_basis=comparison_basis,
                constraints={"_hard_feasible_flag": (">=", 1.0)},
                rounding=rounding,
                bounds=bounds,
                tiebreak_cost_key=tiebreak_cost_key,
                tie_tol=tie_tol,
                uncertain_quantities=uncertain,
            )

            search_cands = []
            coarse_lookup: dict[str, dict[str, float]] = {}
            indep_lookup: dict[str, dict[str, float]] = {}
            for rec in valid_records:
                cid = str(rec["id"]).strip()
                clean_user_inp = copy.deepcopy(rec.get("_validated_inputs") or {})
                inp = {**clean_user_inp, "_ple_cid": cid}
                c_obj = float(rec["coarse_objective"])
                r_obj = float(rec["recomputed_objective"])
                cap = (
                    float(rec[tiebreak_cost_key])
                    if _is_finite_number(rec.get(tiebreak_cost_key))
                    else None
                )
                extra_metrics = dict(rec.get("_validated_metrics") or {})
                metric_ok = (
                    check_feasibility(extra_metrics, explicit_constraints)[0]
                    if explicit_constraints
                    else True
                )
                rounded_user_inp = round_design_inputs(clean_user_inp, rounding)
                bound_ok = (
                    check_bounds_feasibility(rounded_user_inp, bounds)[0]
                    if bounds
                    else True
                )
                if explicit_constraints or bounds:
                    is_feas = (
                        metric_ok
                        and bound_ok
                        and (rec.get("hard_feasible") is not False)
                    )
                else:
                    is_feas = metric_ok and bound_ok and (rec.get("hard_feasible") is True)
                feas_flag = 1.0 if is_feas else 0.0
                if cap is not None:
                    extra_metrics[tiebreak_cost_key] = cap
                c_metrics = {
                    **extra_metrics,
                    "objective": c_obj,
                    "_hard_feasible_flag": feas_flag,
                }
                r_metrics = {
                    **extra_metrics,
                    "objective": r_obj,
                    "_hard_feasible_flag": feas_flag,
                }
                key_raw = json.dumps(inp, sort_keys=True, default=str)
                key_rnd = json.dumps(
                    round_design_inputs(inp, rounding), sort_keys=True, default=str
                )
                coarse_lookup[key_raw] = c_metrics
                indep_lookup[key_rnd] = r_metrics
                indep_lookup.setdefault(key_raw, r_metrics)
                search_cands.append(
                    {
                        "id": cid,
                        "config_family": str(rec.get("config_family") or "default"),
                        "inputs": inp,
                    }
                )

            def _mem_coarse(inp: dict[str, Any]) -> dict[str, float]:
                k = json.dumps(inp, sort_keys=True, default=str)
                return coarse_lookup[k]

            def _mem_indep(inp: dict[str, Any]) -> dict[str, float]:
                k = json.dumps(inp, sort_keys=True, default=str)
                return indep_lookup[k]

            n_cands = len(search_cands)
            raw_formb_eb = args.get("eval_budget", merged.get("eval_budget"))
            formb_budget = (
                max(1, int(raw_formb_eb))
                if isinstance(raw_formb_eb, (int, float))
                and not isinstance(raw_formb_eb, bool)
                else max(8, 4 * n_cands + 8)
            )
            search_res = run_checkpointed_finalist_search(
                problem,
                search_cands,
                _mem_coarse,
                _mem_indep,
                local_ckpt,
                batch_size=max(1, n_cands),
                eval_budget=formb_budget,
                refine_batch_size=0,
                max_finalists=max(3, n_cands),
            )
            for item in search_res.get("finalists") or []:
                if isinstance(item.get("inputs"), dict):
                    item["inputs"].pop("_ple_cid", None)
                if isinstance(item.get("rounded_inputs"), dict):
                    item["rounded_inputs"].pop("_ple_cid", None)
            raw_count = len(raw_records)
            latest_ckpt_obj = None
            had_candidates_supplied = bool(raw_records)

    winner = search_res.get("winner")
    s_tel = search_res.get("telemetry") or {}
    verified_list = search_res.get("finalists") or []
    explicit_batches = args.get("completed_batches")
    completed_batches_count = (
        len(explicit_batches)
        if isinstance(explicit_batches, list)
        else int(s_tel.get("completed_batches") or len(merged.get("completed_batches") or []))
    )
    adv = s_tel.get("modeled_advantage")
    max_disc = float(s_tel.get("recalc_discrepancy") or 0.0)
    b_imp = bool(merged.get("boundary_improving") is True or s_tel.get("boundary_improving"))
    ref_ran = bool(merged.get("refinement_ran") is True or s_tel.get("refinement_ran"))
    refine_recommended = bool(
        not ref_ran and (b_imp or (adv is not None and adv < max_disc))
    )
    total_input_count = len(search_cands) + len(rejected_candidates) if eval_script else raw_count
    telemetry = {
        **s_tel,
        "finalists_count": total_input_count,
        "valid_finalists_count": len(search_cands),
        "rejected_candidates": rejected_candidates,
        "feasible_finalists": sum(1 for f in verified_list if f.get("hard_feasible")),
        "completed_batches_count": completed_batches_count,
        "modeled_advantage": adv,
        "recalc_discrepancy": max_disc,
        "boundary_improving": b_imp,
        "refinement_ran": ref_ran,
        "refinement_recommended": refine_recommended,
        "recommended_winner_id": str(winner["id"]) if isinstance(winner, dict) else "",
        "stop_reason": str(args.get("stop_reason") or s_tel.get("stop_reason") or ""),
    }
    merged["finalists"] = verified_list
    merged["telemetry"] = telemetry
    await engineering_guard._execute(
        session,
        state,
        _finalist_io_op,
        ledger={
            "op": "write_state",
            "state": merged,
            "ckpt": latest_ckpt_obj,
            "clear_ckpt": bool(args.get("reset_checkpoint") and not eval_script),
        },
    )
    overall_ok = bool(winner is not None) if had_candidates_supplied else True
    return json.dumps(
        _json_safe(
            {
                "ok": overall_ok,
                "winner": winner,
                "finalists": verified_list,
                "telemetry": telemetry,
            }
        ),
        ensure_ascii=False,
        allow_nan=False,
    )
