"""Opt-in constrained optimization finalist verification and batch checkpointing.

Kept strictly off by default (`ENABLE_FINALIST_CHECK=0`). Activates only when
explicitly enabled and when the task instruction defines a constrained
optimization objective, bypassing fast-path and memo-only review tasks.
Uses only the Python standard library and zero task-specific identifiers.
"""

from __future__ import annotations

import copy
import json
import math
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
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
    r"\b(?:disposition\s+memo|permission[- ]to[- ]operate\s+memo|witness\s+test\s+reply|"
    r"energization\s+reply|compaction\s+acceptance|review\s+memorandum)\b",
    re.IGNORECASE,
)

FINALIST_SYSTEM_ADDENDUM = """

Constrained optimization finalist protocol (active for optimization objectives):
- Record objective direction (min/max), comparison basis, binding constraints, and uncertain inputs in `finalist_checkpoint`.
- Run candidate sweeps in small checkpointed batches so interrupted commands resume without losing feasible incumbents.
- Before packaging deliverables, retain up to three finalists (best candidate, close neighbor, and a distinct feasible configuration) and re-evaluate all three from raw inputs using the exact rounded values that will appear in deliverables.
- Reconcile baseline and candidate on identical units and assumptions. If the modeled gap between top finalists is smaller than the independent recalculation discrepancy, or the winner sits on an improving grid boundary, run at most one bounded local refinement batch; promote only a strictly feasible improvement (preferring the cheaper valid path on ties) while reserving time for deliverable writing and verification."""

FINALIST_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "finalist_checkpoint",
            "description": (
                "Persist or inspect optimization batch progress, rounded-input"
                " finalist recalculations, refinement trigger status, and stop"
                " telemetry in container scratch storage."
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
                    "uncertain_quantities": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "completed_batches": {
                        "type": "array",
                        "items": {"type": "integer"},
                    },
                    "finalists": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "config_family": {"type": "string"},
                                "rounded_inputs": {"type": "object"},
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
        dec_val = Decimal(str(val))
        if isinstance(rule, int):
            quant = Decimal(f"1e{-rule}")
            if rule <= 0:
                out[key] = int(dec_val.quantize(quant, rounding=ROUND_HALF_UP))
            else:
                out[key] = float(dec_val.quantize(quant, rounding=ROUND_HALF_UP))
        elif isinstance(rule, float) and rule > 0:
            step_dec = Decimal(str(rule))
            snapped = (dec_val / step_dec).quantize(
                Decimal(1), rounding=ROUND_HALF_UP
            ) * step_dec
            out[key] = float(snapped)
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


def _primary_objective(record: dict[str, Any], direction: str, obj_field: str) -> float:
    obj = float(record[obj_field])
    return obj if direction == "min" else -obj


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
            float(r.get(tiebreak_cost_key, math.inf)),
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


def select_finalists(
    feasible_records: list[dict[str, Any]],
    direction: str,
    tiebreak_cost_key: str = "capital_cost",
    tie_tol: float = 1e-6,
    rounding: dict[str, int | float] | None = None,
) -> list[dict[str, Any]]:
    """Selects up to 3 distinct-rounded finalists: best, close neighbor, and distinct family."""
    if not feasible_records:
        return []
    raw_sorted = sorted(
        feasible_records,
        key=lambda r: (
            _primary_objective(r, direction, "coarse_objective"),
            float(r.get(tiebreak_cost_key, math.inf)),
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

    for cand in remaining:
        if cand.get("config_family", "") == best_family:
            selected.append(cand)
            break

    for cand in remaining:
        if cand.get("config_family", "") != best_family and cand not in selected:
            selected.append(cand)
            break

    for cand in remaining:
        if len(selected) >= 3:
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
) -> dict[str, Any]:
    """Executes checkpointed batch sweep, rounded-input finalist verification, and bounded 1-batch refinement."""
    if problem.direction not in ("min", "max"):
        raise ValueError("direction must be 'min' or 'max'")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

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
        payload = {**state, **(extra or {})}
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(checkpoint_path.parent),
            delete=False,
        ) as tmp:
            json.dump(payload, tmp, indent=2)
            tmp_name = tmp.name
        Path(tmp_name).replace(checkpoint_path)

    # Reserve budget for up to 3 finalist independent checks + optional refinement.
    total_batches = (len(candidates) + batch_size - 1) // batch_size
    completed_set = set(state["completed_batches"])
    reserve_for_finalists = min(3, max(1, eval_budget // 5))
    coarse_limit = max(1, eval_budget - reserve_for_finalists)

    for bidx in range(total_batches):
        if bidx in completed_set:
            continue
        if state["evaluated_count"] >= coarse_limit:
            break
        batch = candidates[bidx * batch_size : (bidx + 1) * batch_size]
        batch_records = []
        for cand in batch:
            if state["evaluated_count"] >= coarse_limit:
                break
            metrics = coarse_eval_fn(cand["inputs"])
            state["evaluated_count"] += 1
            feasible, gov_id, gov_margin = check_feasibility(
                metrics, problem.constraints
            )
            batch_records.append(
                {
                    "id": str(cand["id"]),
                    "config_family": str(cand.get("config_family", "default")),
                    "inputs": copy.deepcopy(cand["inputs"]),
                    "coarse_objective": float(metrics["objective"]),
                    "capital_cost": float(
                        metrics.get(
                            problem.tiebreak_cost_key,
                            cand.get(problem.tiebreak_cost_key, 0.0),
                        )
                    ),
                    "coarse_feasible": feasible,
                    "coarse_governing_id": gov_id,
                    "coarse_governing_margin": gov_margin,
                }
            )
        state["coarse_records"].extend(batch_records)
        state["completed_batches"].append(bidx)
        completed_set.add(bidx)
        save_checkpoint()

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
    )

    verified_finalists: list[dict[str, Any]] = list(state["verified_finalists"])
    checked_sigs = {
        _rounded_signature(v, problem.rounding) for v in verified_finalists
    }
    for fin in finalists:
        sig = _rounded_signature(fin, problem.rounding)
        if sig in checked_sigs:
            continue
        if state["evaluated_count"] >= eval_budget and verified_finalists:
            break
        rounded_in = round_design_inputs(fin["inputs"], problem.rounding)
        ind_metrics = independent_eval_fn(rounded_in)
        state["evaluated_count"] += 1
        hard_ok, gov_id, gov_margin = check_feasibility(
            ind_metrics, problem.constraints
        )
        verified_finalists.append(
            {
                **fin,
                "rounded_inputs": rounded_in,
                "recomputed_objective": float(ind_metrics["objective"]),
                "capital_cost": float(
                    ind_metrics.get(
                        problem.tiebreak_cost_key, fin.get("capital_cost", 0.0)
                    )
                ),
                "hard_feasible": hard_ok,
                "governing_id": gov_id,
                "governing_margin": gov_margin,
                "stage": "finalist_recheck",
            }
        )
        checked_sigs.add(sig)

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
            hard_ok, gov_id, gov_margin = check_feasibility(
                ind_metrics, problem.constraints
            )
            entry = {
                **cand,
                "rounded_inputs": rounded_in,
                "recomputed_objective": float(ind_metrics["objective"]),
                "capital_cost": float(
                    ind_metrics.get(
                        problem.tiebreak_cost_key, cand.get("capital_cost", 0.0)
                    )
                ),
                "hard_feasible": hard_ok,
                "governing_id": gov_id,
                "governing_margin": gov_margin,
                "stage": "finalist_fallback",
            }
            verified_finalists.append(entry)
            checked_sigs.add(sig)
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
        stop_reason = "no_candidates_evaluated"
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
                hard_ok, gov_id, gov_margin = check_feasibility(
                    ind_metrics, problem.constraints
                )
                entry = {
                    "id": str(rc["id"]),
                    "config_family": str(rc.get("config_family", "default")),
                    "inputs": copy.deepcopy(rc["inputs"]),
                    "rounded_inputs": rounded_in,
                    "coarse_objective": float(ind_metrics["objective"]),
                    "recomputed_objective": float(ind_metrics["objective"]),
                    "capital_cost": float(
                        ind_metrics.get(
                            problem.tiebreak_cost_key,
                            rc.get(problem.tiebreak_cost_key, 0.0),
                        )
                    ),
                    "hard_feasible": hard_ok,
                    "governing_id": gov_id,
                    "governing_margin": gov_margin,
                    "stage": "bounded_refinement",
                }
                verified_finalists.append(entry)
                checked_sigs.add(sig)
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


def _finalist_scratch_op(root, payload_dict):
    import json
    import tempfile
    from pathlib import Path

    fpath = root / "finalist_state.json"
    current = {}
    if fpath.is_file():
        try:
            current = json.loads(fpath.read_text(encoding="utf-8"))
        except ValueError:
            current = {}
    if payload_dict.get("action") == "status":
        return {"ok": True, "state": current}
    merged = {**current, **{k: v for k, v in payload_dict.items() if k != "action"}}
    finalists = merged.get("finalists") or []
    feasible = [f for f in finalists if f.get("hard_feasible") is True]
    direction = merged.get("direction", "min")
    if len(finalists) >= 2 and all(
        isinstance(f.get("coarse_objective"), (int, float)) for f in finalists[:2]
    ):
        adv = abs(float(finalists[0]["coarse_objective"]) - float(finalists[1]["coarse_objective"]))
    else:
        adv = None
    discs = [
        abs(float(f["coarse_objective"]) - float(f["recomputed_objective"]))
        for f in finalists
        if isinstance(f.get("coarse_objective"), (int, float))
        and isinstance(f.get("recomputed_objective"), (int, float))
    ]
    max_disc = max(discs) if discs else 0.0
    refine_recommended = bool(
        not merged.get("refinement_ran")
        and (
            merged.get("boundary_improving") is True
            or (adv is not None and adv < max_disc)
        )
    )
    if feasible:
        feasible.sort(
            key=lambda f: (
                float(f.get("recomputed_objective", f.get("coarse_objective", 0.0)))
                * (1.0 if direction == "min" else -1.0),
                float(f.get("capital_cost", float("inf"))),
            )
        )
        recommended_id = feasible[0].get("id", "")
    else:
        recommended_id = ""
    telemetry = {
        "finalists_count": len(finalists),
        "feasible_finalists": len(feasible),
        "completed_batches_count": len(merged.get("completed_batches") or []),
        "modeled_advantage": adv,
        "recalc_discrepancy": max_disc,
        "refinement_recommended": refine_recommended,
        "recommended_winner_id": recommended_id,
        "stop_reason": merged.get("stop_reason", ""),
    }
    merged["telemetry"] = telemetry
    with tempfile.TemporaryDirectory(dir=root) as staging:
        pending = Path(staging) / "finalist_state.json"
        pending.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(fpath)
    return {"ok": True, "telemetry": telemetry}


async def handle_finalist_tool(
    session: Any, state: engineering_guard.GuardState, args: dict[str, Any]
) -> str:
    result = await engineering_guard._execute(
        session, state, _finalist_scratch_op, ledger=args
    )
    return json.dumps(result, ensure_ascii=False)
