"""Constraint ledger, cross-file claim reconciliation, deliverable checks, and incumbent recovery."""

from __future__ import annotations

import ast
import base64
import copy
import hashlib
import inspect
import io
import json
import lzma
import math
import os
import pathlib
import posixpath
import re
import tempfile
import tokenize
import uuid
import zlib
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any


@dataclass
class GuardState:
    session_id: str
    workdir: str = "/app"
    constraints: dict[str, dict[str, Any]] = field(default_factory=dict)
    deliverables: list[str] = field(default_factory=list)
    notes: str = ""
    quantities: dict[str, dict[str, Any]] = field(default_factory=dict)
    decisions: dict[str, dict[str, Any]] = field(default_factory=dict)
    has_snapshot: bool = False
    snapshot_paths: list[str] = field(default_factory=list)
    snapshot_digests: dict[str, str] = field(default_factory=dict)
    in_verify: bool = False
    in_repair: bool = False
    has_repair_candidate: bool = False
    repair_candidate_paths: list[str] = field(default_factory=list)
    repair_candidate_digests: dict[str, str] = field(default_factory=dict)
    incumbent_bundle: dict[str, Any] | None = None
    fact_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_audit: dict[str, Any] | None = None
    last_reconcile: dict[str, Any] | None = None
    registered_checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_check_report: dict[str, Any] | None = None
    irreversible_mcp_calls: list[str] = field(default_factory=list)


_STATUSES = ("unknown", "pass", "fail")
_ROLES = ("summary", "objective", "governing_limit")
_EVIDENCE_STATUSES = ("verified", "assumed", "missing")

_DEFAULTS = {
    "description": "",
    "hard": True,
    "source": "",
    "unit": "",
    "bound": "",
    "status": "unknown",
    "evidence": "",
}
_QUANTITY_DEFAULTS: dict[str, Any] = {
    "entity": "",
    "field": "",
    "label": "",
    "basis": "",
    "unit": "",
    "source_path": "",
    "zip_member": "",
    "locator": "",
    "precision": None,
    "destinations": ["final_message"],
    "required": True,
    "role": "summary",
}
_DECISION_DEFAULTS: dict[str, Any] = {
    "entity": "",
    "term": "",
    "evidence": "",
    "threshold": "",
    "action": "",
    "machine_field": "",
    "governing_rule": "",
    "open_issue": "",
    "has_conflict": False,
    "evidence_status": "verified",
    "release_condition": "",
    "destinations": ["final_message"],
}

_PATHS = {"type": "array", "items": {"type": "string"}}
_CONSTRAINT = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "description": {"type": "string"},
        "hard": {"type": "boolean", "default": True},
        "source": {"type": "string"},
        "unit": {"type": "string"},
        "bound": {"type": "string"},
        "status": {"type": "string", "enum": list(_STATUSES), "default": "unknown"},
        "evidence": {"type": "string"},
    },
    "required": ["id"],
    "additionalProperties": False,
}
_QUANTITY = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "entity": {"type": "string"},
        "field": {"type": "string"},
        "label": {"type": "string"},
        "basis": {"type": "string"},
        "unit": {"type": "string"},
        "source_path": {"type": "string"},
        "zip_member": {"type": "string"},
        "locator": {"type": "string"},
        "precision": {"type": ["integer", "null"]},
        "destinations": _PATHS,
        "required": {"type": "boolean", "default": True},
        "role": {"type": "string", "enum": list(_ROLES), "default": "summary"},
    },
    "required": ["id"],
    "additionalProperties": False,
}
_DECISION = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "entity": {"type": "string"},
        "term": {"type": "string"},
        "evidence": {"type": "string"},
        "threshold": {"type": "string"},
        "action": {"type": "string"},
        "machine_field": {"type": "string"},
        "governing_rule": {"type": "string"},
        "open_issue": {"type": "string"},
        "has_conflict": {"type": "boolean", "default": False},
        "evidence_status": {
            "type": "string",
            "enum": list(_EVIDENCE_STATUSES),
            "default": "verified",
        },
        "release_condition": {"type": "string"},
        "destinations": _PATHS,
    },
    "required": ["id"],
    "additionalProperties": False,
}


def _tool(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": [],
                "additionalProperties": False,
            },
        },
    }


GUARD_TOOL_SPECS: list[dict[str, Any]] = [
    _tool(
        "ledger_upsert",
        "Add or update constraints, linked quantities, required decisions, deliverable paths, or notes.",
        {
            "constraints": {"type": "array", "items": _CONSTRAINT},
            "quantities": {"type": "array", "items": _QUANTITY},
            "decisions": {"type": "array", "items": _DECISION},
            "deliverables": _PATHS,
            "notes": {"type": "string"},
        },
    ),
    _tool(
        "audit_deliverables",
        "Check files for missing content, format errors, and empty formula caches. Defaults to all ledger deliverables.",
        {"paths": _PATHS},
    ),
    _tool(
        "snapshot_incumbent",
        "Audit and back up files before revision. Defaults to all ledger deliverables.",
        {"paths": _PATHS},
    ),
]
_GUARD_NAMES = frozenset(tool["function"]["name"] for tool in GUARD_TOOL_SPECS)

ENGINEERING_CHECK_TOOL_SPECS: list[dict[str, Any]] = [
    _tool(
        "run_engineering_checks",
        (
            "Execute and register independent numerical/geometric verification checks"
            " against current files on disk. Supply builtin_checks (each object has"
            " 'kind' in ['network_2d_connectivity' (source_segments, target_segments,"
            " max_gap), 'polyline_polygon_exclusion' (polylines, exclusion_polygons,"
            " allow_boundary_touch), 'solid_3d_clash_and_joints' (segments,"
            " joint_face_tol, cross_service_clearance), 'point_to_network_reach_coverage'"
            " (segments, reach, min_coverage, groups, services, mandatory_targets),"
            " 'schedule_and_envelope_agreement' (scenarios, schedule_values,"
            " reported_governing, direction, required_metrics), 'equipment_inventory_reconciliation'"
            " (source_counts, modeled_counts)] plus optional 'data_path' JSON file"
            " to re-read live deliverables on re-verification without duplicating inline"
            " geometry fields), OR python_code / script_path reading current deliverable"
            " bytes and appending dicts to CHECKS:"
            " CHECKS.append({'id': 'c1', 'op': '<=', 'passed': gap <= 0.5, 'hard': True,"
            " 'actual': gap, 'limit': 0.5, 'detail': 'gap=0.0 m'}) where 'passed' MUST"
            " be a Python bool consistent with 'actual' <op> 'limit'."
        ),
        {
            "paths": _PATHS,
            "builtin_checks": {
                "type": "array",
                "items": {"type": "object"},
            },
            "python_code": {"type": "string"},
            "script_path": {"type": "string"},
            "check_id": {"type": "string"},
            "replace": {"type": "boolean"},
        },
    ),
]
_ENGINEERING_CHECK_NAMES = frozenset(
    tool["function"]["name"] for tool in ENGINEERING_CHECK_TOOL_SPECS
)


def is_guard_tool(name: str) -> bool:
    return name in _GUARD_NAMES


def is_engineering_check_tool(name: str) -> bool:
    return name in _ENGINEERING_CHECK_NAMES


_IRREVERSIBLE = {
    "send",
    "reply",
    "submit",
    "close",
    "delete",
    "remove",
    "approve",
    "publish",
    "finalize",
    "cancel",
    "drop",
}
_MUTATING = {
    "write",
    "update",
    "create",
    "set",
    "add",
    "put",
    "post",
    "patch",
    "edit",
    "insert",
    "upload",
    "save",
}
_READ = (
    "get",
    "list",
    "read",
    "search",
    "find",
    "query",
    "inspect",
    "view",
    "fetch",
    "describe",
    "check",
    "count",
    "status",
)


def classify_mcp_mutability(tool_name: str, description: str = "") -> str:
    # Split camelCase as well as dotted, hyphenated and underscored MCP names.
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", tool_name)
    tokens = re.findall(r"[a-z0-9]+", name.lower())
    actions = set(tokens)
    # A description can flag a side effect, but only a tool name can grant read access.
    actions.update(re.findall(r"[a-z]+", (description or "").lower()))
    if actions & _IRREVERSIBLE:
        return "irreversible"
    if actions & _MUTATING:
        return "mutating"
    if any(t.startswith(_READ) for t in tokens) or ("secret", "word") in pairwise(tokens):
        return "read_only"
    return "mutating"


def render_ledger_anchor(state: GuardState, max_chars: int = 4000) -> str:
    has_data = (
        state.constraints
        or state.deliverables
        or state.notes
        or state.quantities
        or state.decisions
    )
    if max_chars <= 0 or not has_data:
        return ""
    lines = ["## Pinned Engineering Constraint Ledger"]
    if state.deliverables:
        lines.append("Deliverables: " + ", ".join(state.deliverables))
    for key, item in sorted(
        state.constraints.items(), key=lambda pair: not pair[1].get("hard", True)
    ):
        tag = "HARD" if item.get("hard", True) else "SOFT"
        line = f"- [{tag}][{item.get('status', 'unknown')}] {key}: {item.get('description', '')}"
        if item.get("bound") or item.get("unit"):
            line += " | " + item.get("bound", "")
            if item.get("unit"):
                line += f" ({item['unit']})"
        if item.get("source"):
            line += " | src: " + item["source"]
        if item.get("evidence"):
            line += " | evidence: " + item["evidence"]
        lines.append(line)
    if state.quantities:
        lines.append("Linked Quantities:")
        for key, q in sorted(state.quantities.items()):
            src = q.get("source_path", "")
            if q.get("zip_member"):
                src = f"{src}:{q['zip_member']}"
            if q.get("locator"):
                src = f"{src}#{q['locator']}"
            ent = f"[{q['entity']}] " if q.get("entity") else ""
            unit = f" ({q['unit']})" if q.get("unit") else ""
            lines.append(
                f"- {key}: {ent}{q.get('field') or q.get('label') or key}{unit} <- {src}"
            )
    if state.decisions:
        lines.append("Required Decisions:")
        for key, dec in sorted(state.decisions.items()):
            ent = f"[{dec['entity']}] " if dec.get("entity") else ""
            lines.append(
                f"- {key}: {ent}{dec.get('term', '')} | {dec.get('evidence', '')} vs "
                f"{dec.get('threshold', '')} -> {dec.get('action', '')}"
            )
    if state.notes:
        lines.append("Notes: " + state.notes)
    text = "\n".join(lines)
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def _resolve_one_path(state: GuardState, raw_path: str) -> str:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("Expected a non-empty file path")
    path = posixpath if state.workdir.startswith("/") else os.path
    return path.normpath(path.join(state.workdir, raw_path.strip()))


def _resolve_paths(state: GuardState, paths: Any) -> list[str]:
    if not isinstance(paths, list) or any(
        not isinstance(p, str) or not p.strip() for p in paths
    ):
        raise ValueError("Expected an array of non-empty file paths")
    return list(dict.fromkeys(_resolve_one_path(state, p) for p in paths))


def capture_state_bundle(
    state: GuardState,
    summary: str,
    *,
    summary_verified: bool = True,
    claims_ok: bool = False,
    claims_unresolved: int = 0,
) -> dict[str, Any]:
    """Captures a rollback-safe snapshot bundle pairing summary, ledger, and digests.

    Intentionally excludes `irreversible_mcp_calls` so external actions are never
    erased by deliverable rollback. When `summary_verified` is False (e.g. a
    worker snapshot taken mid-run before producing a verified final summary for
    those exact file digests), rollback must rebuild the summary from the
    restored files instead of pairing a newer unverified summary with an older
    backup.
    """
    bundle = {
        "summary": summary if summary_verified else "",
        "summary_verified": bool(summary_verified),
        "claims_ok": bool(claims_ok),
        "claims_unresolved": int(claims_unresolved),
        "constraints": copy.deepcopy(state.constraints),
        "deliverables": list(state.deliverables),
        "notes": state.notes,
        "quantities": copy.deepcopy(state.quantities),
        "decisions": copy.deepcopy(state.decisions),
        "snapshot_paths": list(state.snapshot_paths),
        "snapshot_digests": dict(state.snapshot_digests),
        "registered_checks": copy.deepcopy(state.registered_checks),
        "last_check_report": copy.deepcopy(state.last_check_report),
    }
    state.incumbent_bundle = bundle
    return bundle


async def apply_state_bundle(
    session: Any, state: GuardState, bundle: dict[str, Any]
) -> str:
    """Restores paired ledger metadata and returns the paired summary string."""
    prev_snapshot = (
        state.constraints,
        state.deliverables,
        state.notes,
        state.quantities,
        state.decisions,
    )
    new_constraints = copy.deepcopy(bundle.get("constraints", {}))
    new_deliverables = list(bundle.get("deliverables", []))
    new_notes = str(bundle.get("notes", ""))
    new_quantities = copy.deepcopy(bundle.get("quantities", {}))
    new_decisions = copy.deepcopy(bundle.get("decisions", {}))
    ledger_changed = prev_snapshot != (
        new_constraints,
        new_deliverables,
        new_notes,
        new_quantities,
        new_decisions,
    )
    state.constraints = new_constraints
    state.deliverables = new_deliverables
    state.notes = new_notes
    state.quantities = new_quantities
    state.decisions = new_decisions
    if bundle.get("snapshot_paths"):
        state.snapshot_paths = list(bundle["snapshot_paths"])
    if bundle.get("snapshot_digests"):
        state.snapshot_digests = dict(bundle["snapshot_digests"])
    if "registered_checks" in bundle and isinstance(bundle["registered_checks"], dict):
        state.registered_checks = copy.deepcopy(bundle["registered_checks"])
    if "last_check_report" in bundle:
        state.last_check_report = copy.deepcopy(bundle["last_check_report"])
    state.has_repair_candidate = False
    state.repair_candidate_paths = []
    state.repair_candidate_digests = {}
    state.fact_cache.clear()
    if ledger_changed and hasattr(session, "exec"):
        ledger = {
            "constraints": state.constraints,
            "deliverables": state.deliverables,
            "notes": state.notes,
            "quantities": state.quantities,
            "decisions": state.decisions,
        }
        await _execute(session, state, _persist, ledger=ledger)
    return str(bundle.get("summary", ""))


# These functions are sent as source. Keep their imports and dependencies local
# so each command runs in a fresh interpreter with no harness files installed.
def _container_main(operation, payload):
    import json
    import re
    import tempfile
    from pathlib import Path

    try:
        data = json.loads(payload)
        if isinstance(data, dict) and data.get("payload_file"):
            pf = Path(data["payload_file"])
            try:
                data = json.loads(pf.read_text(encoding="utf-8"))
            finally:
                pf.unlink(missing_ok=True)
        cwd = Path.cwd()
        targets = {}
        for name in data["paths"]:
            # The simulator advertises /app but runs commands in its own sandbox.
            if data["workdir"] == "/app" and name.startswith("/app/"):
                targets[name] = cwd / name[5:]
            else:
                targets[name] = Path(name)
        if data["session_id"] is None:
            if "claims_spec" in data:
                result = operation(targets, data["claims_spec"])
            elif "check_spec" in data:
                result = operation(targets, data["check_spec"], data["workdir"])
            else:
                result = operation(targets)
        else:
            safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", data["session_id"])
            root = Path(tempfile.gettempdir()) / ("ple_work_" + safe_id)
            resolved = root.resolve()
            if (
                root.is_symlink()
                or resolved.is_relative_to(cwd)
                or resolved.is_relative_to(Path(data["workdir"]).resolve())
            ):
                raise ValueError("Unsafe scratch directory")
            root.mkdir(mode=0o700, exist_ok=True)
            if "ledger" in data:
                result = operation(root, data["ledger"])
            elif "slot" in data:
                result = operation(root, targets, data["slot"])
            else:
                result = operation(root, targets)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        result = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(result))


def _persist(root, ledger):
    import json
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(dir=root) as staging:
        pending = Path(staging) / "requirements.json"
        pending.write_text(
            json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        pending.replace(root / pending.name)
    return {
        "ok": True,
        "constraints": len(ledger["constraints"]),
        "quantities": len(ledger.get("quantities", {})),
        "decisions": len(ledger.get("decisions", {})),
        "deliverables": ledger["deliverables"],
    }


def _audit(targets):
    import ast
    import csv
    import hashlib
    import json
    import re
    import shutil
    import tempfile
    import xml.etree.ElementTree as ET
    import zipfile
    from pathlib import Path

    try:
        import tomllib
    except ImportError:
        tomllib = None

    max_zip_bytes = 100 * 1024 * 1024
    max_zip_members = 100
    max_listed_members = 50
    max_structured_bytes = 16 * 1024 * 1024
    max_jsonl_bytes = 32 * 1024 * 1024
    max_warnings_per_file = 8
    max_total_warnings = 30
    office = {
        "xlsx": "xl/workbook.xml",
        "docx": "word/document.xml",
        "pptx": "ppt/presentation.xml",
    }
    text_formats = {
        "md",
        "markdown",
        "txt",
        "text",
        "yaml",
        "yml",
        "html",
        "htm",
        "css",
        "js",
        "ts",
        "tsv",
        "log",
        "rst",
        "tex",
        "ini",
        "cfg",
        "sql",
        "sh",
        "ipynb",
        "m",
        "r",
        "c",
        "h",
        "cpp",
        "java",
    }
    exact_formula_error = re.compile(
        r"^(?:#REF!|#DIV/0!|#VALUE!|#NAME\?|#N/A|#NUM!|#NULL!|Err:\d+)$",
        re.IGNORECASE,
    )
    odf_msg = (
        "Unsupported OpenDocument format; PLE graders only extract"
        " .docx/.xlsx/.pptx/.pdf/text"
    )

    def add_warn(bucket, msg):
        if len(bucket) < max_warnings_per_file:
            bucket.append(msg)

    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    def check_xlsx_formula_caches(archive, entries, warnings, skipped, label):
        uncached_in_book = 0
        for entry in entries:
            name = entry.filename
            if not re.fullmatch(r"xl/worksheets/[^/]+\.xml", name):
                continue
            if entry.file_size > max_structured_bytes:
                skipped.append(
                    f"{label}{name}: skipped cache scan (exceeds 16 MiB XML cap)"
                )
                continue
            try:
                with archive.open(entry) as stream:
                    for _, elem in ET.iterparse(stream, events=("end",)):
                        tag = elem.tag.rsplit("}", 1)[-1]
                        if tag == "c":
                            cell_ref = elem.attrib.get("r", "?")
                            cell_type = elem.attrib.get("t", "")
                            f_elem = None
                            v_elem = None
                            is_elem = None
                            for child in elem:
                                ctag = child.tag.rsplit("}", 1)[-1]
                                if ctag == "f":
                                    f_elem = child
                                elif ctag == "v":
                                    v_elem = child
                                elif ctag == "is":
                                    is_elem = child
                            if f_elem is not None:
                                has_cache = False
                                if cell_type == "inlineStr" and is_elem is not None:
                                    has_cache = bool("".join(is_elem.itertext()).strip())
                                elif v_elem is not None and v_elem.text is not None:
                                    has_cache = v_elem.text.strip() != ""
                                if not has_cache and uncached_in_book < max_warnings_per_file:
                                    uncached_in_book += 1
                                    add_warn(
                                        warnings,
                                        f"{name}:{cell_ref}: formula cell has no cached"
                                        " value; recalculate workbook or populate cached"
                                        " value for value-only readers",
                                    )
                            elem.clear()
                        elif tag == "row":
                            elem.clear()
            except ET.ParseError as exc:
                add_warn(warnings, f"{name}: worksheet XML parse warning: {exc}")

    def check_archive(path, fmt, issues, warnings, skipped, members=None, depth=0, label=""):
        if not zipfile.is_zipfile(path):
            issues.append("Invalid ZIP archive")
            return
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad is not None:
                issues.append(f"Corrupt ZIP entry: {bad}")
            entries = archive.infolist()
            if fmt == "zip":
                files = [e for e in entries if not e.is_dir()]
                if members is not None:
                    members.extend(e.filename for e in files[:max_listed_members])
                if not files or not any(e.file_size > 0 for e in files):
                    issues.append("ZIP contains no non-empty files")
                    return
                total_uncompressed = sum(e.file_size for e in files)
                if depth > 0:
                    skipped.append(f"{label}nested ZIP member inspection skipped at depth {depth}")
                    return
                if len(files) > max_zip_members or total_uncompressed > max_zip_bytes:
                    skipped.append(
                        f"{label}ZIP member inspection skipped"
                        f" ({len(files)} files, {total_uncompressed} bytes exceeds budget)"
                    )
                    return
                staging = tempfile.mkdtemp(prefix="ple_zip_audit_")
                try:
                    extracted = 0
                    for idx, entry in enumerate(files):
                        mname = entry.filename
                        mfmt = Path(mname).suffix.lower().lstrip(".")
                        missues, mwarnings, mskipped = [], [], []
                        if mfmt in ("odt", "ods", "odp"):
                            missues.append(odf_msg)
                        elif entry.file_size == 0:
                            missues.append("Empty file")
                        else:
                            mpath = Path(staging) / (
                                f"member_{idx}.{mfmt}" if mfmt else f"member_{idx}"
                            )
                            try:
                                msize = 0
                                with archive.open(entry) as src, mpath.open("wb") as dst:
                                    while chunk := src.read(65536):
                                        msize += len(chunk)
                                        extracted += len(chunk)
                                        if extracted > max_zip_bytes:
                                            raise ValueError(
                                                "ZIP uncompressed payload exceeds 100 MiB guard"
                                            )
                                        dst.write(chunk)
                                if msize == 0:
                                    missues.append("Empty file")
                                else:
                                    validate(
                                        mpath,
                                        mfmt,
                                        msize,
                                        missues,
                                        mwarnings,
                                        mskipped,
                                        depth=depth + 1,
                                        label=f"{mname}: ",
                                    )
                            except Exception as exc:  # noqa: BLE001 - isolate member failures
                                missues.append(f"{type(exc).__name__}: {exc}")
                        issues.extend(f"zip member '{mname}': {i}" for i in missues)
                        for w in mwarnings:
                            add_warn(warnings, f"zip member '{mname}': {w}")
                        skipped.extend(f"zip member '{mname}': {s}" for s in mskipped)
                finally:
                    shutil.rmtree(staging, ignore_errors=True)
                return
            required = office[fmt]
            if required not in archive.namelist():
                issues.append(f"Missing {required}")
            elif fmt != "xlsx" and not archive.getinfo(required).file_size:
                issues.append(f"Empty {required}")
            if fmt == "xlsx":
                for entry in entries:
                    name = entry.filename
                    if name != "xl/sharedStrings.xml" and not re.fullmatch(
                        r"xl/worksheets/[^/]+\.xml", name
                    ):
                        continue
                    if entry.file_size > max_structured_bytes:
                        continue
                    try:
                        with archive.open(entry) as stream:
                            if name == "xl/sharedStrings.xml":
                                for _, elem in ET.iterparse(stream, events=("end",)):
                                    st_tag = elem.tag.rsplit("}", 1)[-1]
                                    if st_tag == "si":
                                        txt = "".join(elem.itertext()).strip()
                                        if exact_formula_error.fullmatch(txt):
                                            issues.append(
                                                f"Excel formula error {txt} in {name}"
                                            )
                                            break
                                        elem.clear()
                            else:
                                for _, elem in ET.iterparse(stream, events=("end",)):
                                    st_tag = elem.tag.rsplit("}", 1)[-1]
                                    if st_tag == "c":
                                        ctype = elem.attrib.get("t", "")
                                        cell_txt = ""
                                        for child in elem:
                                            ctag = child.tag.rsplit("}", 1)[-1]
                                            if ctag in ("v", "is"):
                                                cell_txt = "".join(child.itertext()).strip()
                                        if ctype == "e" or exact_formula_error.fullmatch(cell_txt):
                                            tok = cell_txt or "#ERROR!"
                                            issues.append(
                                                f"Excel formula error {tok} in {name}"
                                            )
                                            break
                                        elem.clear()
                                    elif st_tag == "row":
                                        elem.clear()
                    except ET.ParseError as exc:
                        issues.append(f"Invalid Excel XML in {name}: {exc}")
                check_xlsx_formula_caches(archive, entries, warnings, skipped, label)

    def check_python_ast(tree, warnings):
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                seen = set()
                for key in node.keys:
                    if isinstance(key, ast.Constant):
                        marker = (type(key.value), key.value)
                        if marker in seen:
                            add_warn(
                                warnings,
                                f"line {key.lineno}: duplicate literal dict key"
                                f" {key.value!r} overwrites earlier entry",
                            )
                        else:
                            seen.add(marker)
            elif isinstance(node, ast.Raise) and node.exc is not None:
                exc_node = node.exc
                fn = exc_node.func if isinstance(exc_node, ast.Call) else exc_node
                if isinstance(fn, ast.Name) and fn.id == "NotImplementedError":
                    add_warn(
                        warnings,
                        f"line {node.lineno}: unresolved NotImplementedError stub",
                    )

    def validate(path, fmt, size, issues, warnings, skipped, depth=0, label=""):
        if fmt in office or fmt == "zip":
            check_archive(
                path, fmt, issues, warnings, skipped, depth=depth, label=label
            )
        elif fmt in ("pdf", "ifc"):
            with path.open("rb") as stream:
                head = stream.read(1024)
                stream.seek(max(0, size - 4096))
                tail = stream.read()
                if fmt == "pdf":
                    if b"%PDF-" not in head or b"%%EOF" not in tail:
                        issues.append("Missing PDF header or %%EOF")
                else:
                    if (
                        not re.search(rb"(?<!END-)ISO-10303-21;", head)
                        or b"END-ISO-10303-21;" not in tail
                    ):
                        issues.append("Missing IFC header or trailer")
                    stream.seek(0)
                    entity = re.compile(rb"^\s*#\d+\s*=\s*IFC")
                    if not any(entity.match(line) for line in stream):
                        issues.append("Missing IFC entity")
        elif fmt == "py":
            tree = ast.parse(path.read_text(encoding="utf-8"))
            check_python_ast(tree, warnings)
        elif fmt == "json":
            json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
        elif fmt in ("jsonl", "ndjson"):
            if size > max_jsonl_bytes:
                skipped.append(f"{label}skipped {fmt.upper()} parse (exceeds 32 MiB cap)")
                return
            records = 0
            with path.open(encoding="utf-8") as stream:
                for lineno, raw_line in enumerate(stream, start=1):
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    records += 1
                    try:
                        json.loads(stripped, parse_constant=reject_constant)
                    except Exception as exc:  # noqa: BLE001
                        issues.append(
                            f"Invalid {fmt.upper()} at line {lineno}: {type(exc).__name__}: {exc}"
                        )
                        return
            if records == 0:
                issues.append(f"No JSON records in {fmt.upper()}")
        elif fmt in ("xml", "svg"):
            if size > max_structured_bytes:
                skipped.append(f"{label}skipped {fmt.upper()} parse (exceeds 16 MiB cap)")
                return
            raw_xml = path.read_text(encoding="utf-8")
            if "<!ENTITY" in raw_xml[:8192].upper():
                issues.append(f"Disallowed XML ENTITY declaration in {fmt.upper()}")
                return
            try:
                ET.fromstring(raw_xml)
            except ET.ParseError as exc:
                issues.append(f"Invalid {fmt.upper()}: {exc}")
        elif fmt == "toml":
            if tomllib is None:
                skipped.append(f"{label}tomllib parser unavailable")
                return
            if size > max_structured_bytes:
                skipped.append(f"{label}skipped TOML parse (exceeds 16 MiB cap)")
                return
            try:
                tomllib.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                issues.append(f"Invalid TOML: {exc}")
        elif fmt == "csv":
            with path.open(encoding="utf-8", newline="") as stream:
                nonempty = False
                for row in csv.reader(stream, strict=True):
                    if any(cell.strip() for cell in row):
                        nonempty = True
                if not nonempty:
                    issues.append("No non-empty CSV rows")
        elif fmt in text_formats:
            with path.open(encoding="utf-8") as stream:
                while stream.read(65536):
                    pass

    def list_dir_files(root_dir):
        root_res = root_dir.resolve()
        out = []
        for f in sorted(root_dir.rglob("*"), key=lambda p: p.relative_to(root_dir).as_posix()):
            rel_parts = f.relative_to(root_dir).parts
            if any(pt.startswith(".") or pt == "__pycache__" for pt in rel_parts):
                continue
            if not f.is_file():
                continue
            try:
                if not f.resolve().is_relative_to(root_res):
                    continue
            except OSError:
                continue
            out.append((f.relative_to(root_dir).as_posix(), f))
        return out

    checked, all_issues, all_warnings, all_skipped = [], [], [], []
    digests = {}
    for name, path in targets.items():
        issues, warnings, skipped = [], [], []
        members = [] if path.suffix.lower() == ".zip" else None
        fmt = path.suffix.lower().lstrip(".")
        exists, size = False, 0
        digest = ""
        if fmt in ("odt", "ods", "odp"):
            issues.append(odf_msg)
        try:
            if path.is_dir():
                exists = True
                fmt = "dir"
                dir_files = list_dir_files(path)
                members = [rel for rel, _ in dir_files[:max_listed_members]]
                sizes_map = {rel: f.stat().st_size for rel, f in dir_files}
                size = sum(sizes_map.values())
                if not dir_files or size == 0:
                    issues.append("Directory contains no non-empty files")
                elif len(dir_files) > max_zip_members or size > max_zip_bytes:
                    tree_h = hashlib.sha256()
                    for rel, f in dir_files:
                        st = f.stat()
                        tree_h.update(f"{rel}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
                    digest = tree_h.hexdigest()
                    digests[name] = digest
                    skipped.append(
                        f"Directory member inspection skipped ({len(dir_files)} files, {size} bytes exceeds budget)"
                    )
                else:
                    tree_h = hashlib.sha256()
                    for rel, f in dir_files:
                        fsize = sizes_map[rel]
                        with f.open("rb") as fh:
                            fsha = hashlib.file_digest(fh, "sha256").hexdigest()
                        tree_h.update(f"{rel}\0{fsize}\0{fsha}\n".encode())
                        mfmt = f.suffix.lower().lstrip(".")
                        missues, mwarnings, mskipped = [], [], []
                        if mfmt in ("odt", "ods", "odp"):
                            missues.append(odf_msg)
                        elif fsize == 0:
                            missues.append("Empty file")
                        elif mfmt == "zip":
                            check_archive(
                                f, mfmt, missues, mwarnings, mskipped, depth=1, label=f"{rel}: "
                            )
                        else:
                            validate(
                                f, mfmt, fsize, missues, mwarnings, mskipped, depth=1, label=f"{rel}: "
                            )
                        issues.extend(f"dir member '{rel}': {i}" for i in missues)
                        for w in mwarnings:
                            add_warn(warnings, f"dir member '{rel}': {w}")
                        skipped.extend(f"dir member '{rel}': {s}" for s in mskipped)
                    digest = tree_h.hexdigest()
                    digests[name] = digest
            else:
                exists = path.is_file()
                if not exists:
                    issues.append("Missing file")
                else:
                    size = path.stat().st_size
                    if size == 0:
                        issues.append("Empty file")
                    else:
                        with path.open("rb") as stream:
                            digest = hashlib.file_digest(stream, "sha256").hexdigest()
                        digests[name] = digest
                        if fmt == "zip":
                            check_archive(
                                path,
                                fmt,
                                issues,
                                warnings,
                                skipped,
                                members=members,
                                depth=0,
                            )
                        else:
                            validate(path, fmt, size, issues, warnings, skipped, depth=0)
        except Exception as exc:  # noqa: BLE001 - isolate parser failures per deliverable
            issues.append(f"{type(exc).__name__}: {exc}")
        record = {
            "path": name,
            "exists": exists,
            "size": size,
            "format": fmt,
            "ok": not issues,
            "issues": issues,
        }
        if digest:
            record["sha256"] = digest
        if warnings:
            record["warnings"] = warnings
        if skipped:
            record["skipped"] = skipped
        if members is not None:
            record["members"] = members
        checked.append(record)
        all_issues.extend(f"{name}: {issue}" for issue in issues)
        for warning in warnings:
            if len(all_warnings) < max_total_warnings:
                all_warnings.append(f"{name}: {warning}")
        all_skipped.extend(f"{name}: {item}" for item in skipped)
    return {
        "ok": not all_issues,
        "checked": checked,
        "digests": digests,
        "issues": all_issues,
        "warnings": all_warnings,
        "skipped": all_skipped,
    }


def _snapshot(root, targets, slot="incumbent_backup"):
    import hashlib
    import json
    import shutil
    import tempfile
    from pathlib import Path

    def list_dir_files(root_dir):
        root_res = root_dir.resolve()
        out = []
        for f in sorted(root_dir.rglob("*"), key=lambda p: p.relative_to(root_dir).as_posix()):
            rel_parts = f.relative_to(root_dir).parts
            if any(pt.startswith(".") or pt == "__pycache__" for pt in rel_parts):
                continue
            if not f.is_file() or not f.resolve().is_relative_to(root_res):
                continue
            out.append((f.relative_to(root_dir).as_posix(), f))
        return out

    free = shutil.disk_usage(tempfile.gettempdir()).free
    if free < 250 * 1024 * 1024:
        return {"ok": False, "reason": "insufficient_free_space"}
    dir_entries = {}
    sizes = {}
    for name, path in targets.items():
        if path.is_dir():
            dfiles = list_dir_files(path)
            if len(dfiles) > 100:
                return {"ok": False, "reason": "directory_too_many_files"}
            dir_entries[name] = [(rel, f, f.stat().st_size) for rel, f in dfiles]
            sizes[name] = sum(sz for _, _, sz in dir_entries[name])
        else:
            sizes[name] = path.stat().st_size
    total = sum(sizes.values())
    if total > 100 * 1024 * 1024:
        return {"ok": False, "reason": "backup_too_large"}

    backup = root / slot
    digests = {}
    with tempfile.TemporaryDirectory(dir=root) as staging:
        pending = Path(staging) / "pending"
        pending.mkdir()
        manifest = {}
        for index, (name, path) in enumerate(targets.items()):
            if name in dir_entries:
                stored = pending / f"{index}_dir"
                stored.mkdir()
                tree_h = hashlib.sha256()
                files_meta = {}
                for rel, src_f, expected_sz in dir_entries[name]:
                    dst_f = stored / rel
                    dst_f.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_f, dst_f)
                    if dst_f.stat().st_size != expected_sz:
                        raise ValueError(f"File changed during snapshot: {name}/{rel}")
                    with dst_f.open("rb") as stream:
                        fsha = hashlib.file_digest(stream, "sha256").hexdigest()
                    tree_h.update(f"{rel}\0{expected_sz}\0{fsha}\n".encode())
                    files_meta[rel] = {"size": expected_sz, "sha256": fsha}
                digest = tree_h.hexdigest()
                manifest[stored.name] = {
                    "path": name,
                    "kind": "dir",
                    "size": sizes[name],
                    "sha256": digest,
                    "files": files_meta,
                }
                digests[name] = digest
            else:
                stored = pending / f"{index}_{path.name}"
                shutil.copy2(path, stored)
                if stored.stat().st_size != sizes[name]:
                    raise ValueError(f"File changed during snapshot: {name}")
                with stored.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                manifest[stored.name] = {
                    "path": name,
                    "kind": "file",
                    "size": sizes[name],
                    "sha256": digest,
                }
                digests[name] = digest
        (pending / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        # Publish only a complete snapshot, keeping the old one on copy failure.
        previous = Path(staging) / "previous"
        if backup.exists():
            backup.replace(previous)
        try:
            pending.replace(backup)
        except OSError:
            if previous.exists():
                previous.replace(backup)
            raise
    return {
        "ok": True,
        "backed_up": list(targets),
        "total_bytes": total,
        "free_bytes": free,
        "digests": digests,
    }


def _restore(root, targets, slot="incumbent_backup"):
    import hashlib
    import json
    import shutil
    import tempfile
    from pathlib import Path

    backup = root / slot
    manifest = json.loads((backup / "manifest.json").read_text(encoding="utf-8"))
    by_path = {
        entry["path"]: (stored, entry)
        for stored, entry in manifest.items()
        if isinstance(entry, dict) and "path" in entry
    }
    if not targets or len(by_path) != len(manifest) or set(by_path) != set(targets):
        raise ValueError("Snapshot manifest does not match snapshot paths")

    def verify_file(path, size, sha256, label):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != size or digest != sha256:
            raise ValueError(f"Size or SHA-256 mismatch: {label}")

    restored, issues = [], []
    with tempfile.TemporaryDirectory(dir=root) as staging:
        # Verify all staged copies before replacing any destination. A cross-device
        # rename must fail safely rather than write a partial file in the workdir.
        for name in targets:
            stored, entry = by_path[name]
            if entry.get("kind") == "dir":
                pending_dir = Path(staging) / stored
                pending_dir.mkdir()
                tree_h = hashlib.sha256()
                files_meta = entry.get("files") or {}
                for rel in sorted(files_meta):
                    fmeta = files_meta[rel]
                    dst_f = pending_dir / rel
                    dst_f.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(backup / stored / rel, dst_f)
                    verify_file(dst_f, fmeta["size"], fmeta["sha256"], f"{name}/{rel}")
                    tree_h.update(f"{rel}\0{fmeta['size']}\0{fmeta['sha256']}\n".encode())
                if tree_h.hexdigest() != entry["sha256"]:
                    raise ValueError(f"Directory digest mismatch: {name}")
            else:
                pending = Path(staging) / stored
                shutil.copy2(backup / stored, pending)
                verify_file(pending, entry["size"], entry["sha256"], name)
        for name, path in targets.items():
            stored, entry = by_path[name]
            try:
                if entry.get("kind") == "dir":
                    if path.exists() and not path.is_dir():
                        path.unlink()
                    path.mkdir(parents=True, exist_ok=True)
                    files_meta = entry.get("files") or {}
                    root_res = path.resolve()
                    for existing in sorted(path.rglob("*"), reverse=True):
                        rel_parts = existing.relative_to(path).parts
                        if any(pt.startswith(".") or pt == "__pycache__" for pt in rel_parts):
                            continue
                        rel_s = existing.relative_to(path).as_posix()
                        if existing.is_file() and existing.resolve().is_relative_to(root_res) and rel_s not in files_meta:
                            existing.unlink()
                    for rel, fmeta in sorted(files_meta.items()):
                        dest_f = path / rel
                        dest_f.parent.mkdir(parents=True, exist_ok=True)
                        (Path(staging) / stored / rel).replace(dest_f)
                        verify_file(dest_f, fmeta["size"], fmeta["sha256"], f"{name}/{rel}")
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    (Path(staging) / stored).replace(path)
                    verify_file(path, entry["size"], entry["sha256"], name)
                restored.append(name)
            except (OSError, ValueError) as exc:
                issues.append(f"{name}: {exc}")
    restored_digests = {
        name: by_path[name][1]["sha256"]
        for name in targets
        if name in restored
    }
    return {
        "ok": not issues,
        "restored": restored,
        "digests": restored_digests,
        "issues": issues,
    }


def _promote_slot(root, _targets, slot="repair_candidate_backup"):
    import shutil

    candidate = root / slot
    incumbent = root / "incumbent_backup"
    if not candidate.exists():
        return {"ok": False, "reason": "no_candidate_snapshot"}
    previous = root / "incumbent_prev_tmp"
    if previous.exists():
        shutil.rmtree(previous, ignore_errors=True)
    if incumbent.exists():
        incumbent.replace(previous)
    try:
        candidate.replace(incumbent)
    except OSError:
        if previous.exists():
            previous.replace(incumbent)
        raise
    if previous.exists():
        shutil.rmtree(previous, ignore_errors=True)
    return {"ok": True}


def _inspect_claims(targets, claims_spec):
    import csv
    import hashlib
    import io
    import json
    import posixpath
    import re
    import xml.etree.ElementTree as ET
    import zipfile
    from pathlib import Path

    max_doc_bytes = 512 * 1024
    max_member_bytes = 32 * 1024 * 1024

    def reject_constant(val):
        raise ValueError(f"Invalid JSON constant: {val}")

    def load_bytes(path_key, zip_member=""):
        p = targets.get(path_key)
        if p is None or not p.is_file():
            return None, None, "missing_file"
        with p.open("rb") as fh:
            outer_digest = hashlib.file_digest(fh, "sha256").hexdigest()
        if not zip_member:
            size = p.stat().st_size
            if size > max_member_bytes:
                return None, outer_digest, "exceeds_size_cap"
            return p.read_bytes(), outer_digest, ""
        if not zipfile.is_zipfile(p):
            return None, outer_digest, "invalid_zip"
        with zipfile.ZipFile(p) as zf:
            names = zf.namelist()
            chosen = zip_member if zip_member in names else None
            if chosen is None:
                norm_target = zip_member.lstrip("./")
                for candidate in names:
                    if candidate.lstrip("./") == norm_target or candidate.endswith(
                        "/" + norm_target
                    ):
                        chosen = candidate
                        break
            if chosen is None:
                return None, outer_digest, f"missing_zip_member:{zip_member}"
            info = zf.getinfo(chosen)
            if info.file_size > max_member_bytes:
                return None, outer_digest, "member_exceeds_size_cap"
            raw = zf.read(chosen)
            member_digest = hashlib.sha256(raw).hexdigest()
            return raw, f"{outer_digest}:{member_digest}", ""

    def read_xlsx_locator(raw_bytes, locator):
        sheet_req, cell_req = "", locator.strip()
        if "!" in cell_req:
            sheet_req, cell_req = cell_req.split("!", 1)
            sheet_req = sheet_req.strip().strip("'\"")
        cell_req = cell_req.strip().replace("$", "").upper()
        if not re.fullmatch(r"[A-Z]+\d+", cell_req):
            return {"status": "invalid_locator", "reason": f"Invalid cell ref: {locator}"}
        try:
            zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
        except zipfile.BadZipFile:
            return {"status": "error", "reason": "Invalid XLSX archive"}
        with zf:
            names = set(zf.namelist())
            shared = []
            if "xl/sharedStrings.xml" in names:
                sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in sroot:
                    if si.tag.rsplit("}", 1)[-1] == "si":
                        shared.append("".join(si.itertext()))
            sheet_map = {}
            first_sheet = None
            if "xl/workbook.xml" in names:
                rels = {}
                if "xl/_rels/workbook.xml.rels" in names:
                    rroot = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
                    for rel in rroot:
                        if rel.tag.rsplit("}", 1)[-1] == "Relationship":
                            rid = rel.attrib.get("Id", "")
                            target = rel.attrib.get("Target", "")
                            if target.startswith("/"):
                                norm = target.lstrip("/")
                            else:
                                norm = posixpath.normpath(posixpath.join("xl", target))
                            rels[rid] = norm
                wbroot = ET.fromstring(zf.read("xl/workbook.xml"))
                for elem in wbroot.iter():
                    if elem.tag.rsplit("}", 1)[-1] == "sheet":
                        sname = elem.attrib.get("name", "")
                        rid = ""
                        for k, v in elem.attrib.items():
                            if (
                                k.endswith("}id") or k in ("r:id", "id")
                            ) and v in rels:
                                rid = v
                                break
                        target_xml = rels.get(rid, "")
                        if sname and target_xml in names:
                            sheet_map[sname] = target_xml
                            sheet_map[sname.lower()] = target_xml
                            if first_sheet is None:
                                first_sheet = target_xml
            if first_sheet is None and "xl/worksheets/sheet1.xml" in names:
                first_sheet = "xl/worksheets/sheet1.xml"
            if sheet_req:
                target_sheet = sheet_map.get(sheet_req) or sheet_map.get(
                    sheet_req.lower()
                )
                if not target_sheet:
                    return {
                        "status": "missing_locator",
                        "reason": f"Missing worksheet {sheet_req!r}",
                    }
            else:
                target_sheet = first_sheet
            if not target_sheet or target_sheet not in names:
                return {"status": "missing_locator", "reason": "No worksheet XML found"}

            wsroot = ET.fromstring(zf.read(target_sheet))
            for elem in wsroot.iter():
                if elem.tag.rsplit("}", 1)[-1] != "c":
                    continue
                if elem.attrib.get("r", "").upper() != cell_req:
                    continue
                ctype = elem.attrib.get("t", "")
                f_elem = None
                v_elem = None
                is_elem = None
                for child in elem:
                    ctag = child.tag.rsplit("}", 1)[-1]
                    if ctag == "f":
                        f_elem = child
                    elif ctag == "v":
                        v_elem = child
                    elif ctag == "is":
                        is_elem = child
                if ctype == "e":
                    err_txt = (v_elem.text if v_elem is not None else "") or "ERROR"
                    return {
                        "status": "error",
                        "reason": f"Excel formula error {err_txt} at {locator}",
                    }
                if ctype == "inlineStr" and is_elem is not None:
                    txt = "".join(is_elem.itertext()).strip()
                elif ctype == "s" and v_elem is not None and (v_elem.text or "").strip():
                    idx = int(v_elem.text.strip())
                    txt = shared[idx] if 0 <= idx < len(shared) else ""
                else:
                    raw_v = (v_elem.text if v_elem is not None else None)
                    if f_elem is not None and (raw_v is None or raw_v.strip() == ""):
                        return {
                            "status": "missing_cache",
                            "reason": f"Formula cell {locator} has no cached value",
                        }
                    txt = (raw_v or "").strip()
                if txt == "":
                    return {
                        "status": "empty_cell",
                        "reason": f"Cell {locator} is empty",
                    }
                cleaned = txt.replace(",", "").lstrip("$").strip()
                try:
                    return {"status": "ok", "number": float(cleaned), "raw": txt}
                except ValueError:
                    return {"status": "ok", "text": txt, "raw": txt}
            return {
                "status": "missing_locator",
                "reason": f"Cell {cell_req} not found in {target_sheet}",
            }

    def read_json_locator(raw_bytes, locator):
        data = json.loads(raw_bytes.decode("utf-8"), parse_constant=reject_constant)
        path_expr = locator.strip()
        if path_expr.startswith("$"):
            path_expr = path_expr[1:].lstrip(".")
        cur = data
        if path_expr:
            for token in re.findall(r"[^.\[\]]+|\[\d+\]", path_expr):
                if token.startswith("[") and token.endswith("]"):
                    idx = int(token[1:-1])
                    if not isinstance(cur, list) or idx >= len(cur):
                        return {
                            "status": "missing_locator",
                            "reason": f"Index {token} missing",
                        }
                    cur = cur[idx]
                else:
                    if not isinstance(cur, dict) or token not in cur:
                        return {
                            "status": "missing_locator",
                            "reason": f"Key {token!r} missing",
                        }
                    cur = cur[token]
        if isinstance(cur, bool):
            return {"status": "ok", "text": str(cur), "raw": str(cur)}
        if isinstance(cur, (int, float)):
            return {"status": "ok", "number": float(cur), "raw": str(cur)}
        if isinstance(cur, str):
            cleaned = cur.replace(",", "").lstrip("$").strip()
            try:
                return {"status": "ok", "number": float(cleaned), "raw": cur}
            except ValueError:
                return {"status": "ok", "text": cur, "raw": cur}
        return {"status": "invalid_locator", "reason": f"Non-scalar JSON value at {locator}"}

    def read_csv_locator(raw_bytes, locator, delimiter=","):
        rows = list(
            csv.reader(
                io.StringIO(raw_bytes.decode("utf-8"), newline=""), delimiter=delimiter
            )
        )
        if not rows:
            return {"status": "missing_locator", "reason": "Empty CSV"}
        loc = locator.strip()
        m_rc = re.fullmatch(r"row:([^,]+),col:(.+)", loc, re.IGNORECASE)
        if m_rc:
            row_key = m_rc.group(1).strip().lower()
            col_key = m_rc.group(2).strip().lower()
            headers = [h.strip().lower() for h in rows[0]]
            if col_key not in headers:
                return {
                    "status": "missing_locator",
                    "reason": f"CSV column {col_key!r} not found",
                }
            cidx = headers.index(col_key)
            for row in rows[1:]:
                if any(cell.strip().lower() == row_key for cell in row):
                    if cidx >= len(row):
                        return {"status": "empty_cell", "reason": "CSV cell missing"}
                    txt = row[cidx].strip()
                    cleaned = txt.replace(",", "").lstrip("$").strip()
                    try:
                        return {"status": "ok", "number": float(cleaned), "raw": txt}
                    except ValueError:
                        return {"status": "ok", "text": txt, "raw": txt}
            return {
                "status": "missing_locator",
                "reason": f"CSV row {row_key!r} not found",
            }
        m_a1 = re.fullmatch(r"([A-Z]+)(\d+)", loc.replace("$", "").upper())
        if m_a1:
            col_s, row_s = m_a1.group(1), m_a1.group(2)
            cidx = 0
            for ch in col_s:
                cidx = cidx * 26 + (ord(ch) - ord("A") + 1)
            cidx -= 1
            ridx = int(row_s) - 1
            if 0 <= ridx < len(rows) and 0 <= cidx < len(rows[ridx]):
                txt = rows[ridx][cidx].strip()
                cleaned = txt.replace(",", "").lstrip("$").strip()
                try:
                    return {"status": "ok", "number": float(cleaned), "raw": txt}
                except ValueError:
                    return {"status": "ok", "text": txt, "raw": txt}
        return {"status": "missing_locator", "reason": f"Unmatched CSV locator {locator!r}"}

    def extract_doc_text(raw_bytes, fmt):
        if fmt == "docx":
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                if "word/document.xml" not in zf.namelist():
                    return ""
                root = ET.fromstring(zf.read("word/document.xml"))
                paras = []
                for elem in root.iter():
                    tag = elem.tag.rsplit("}", 1)[-1]
                    if tag == "tr":
                        cells = []
                        for child in elem.iter():
                            if child.tag.rsplit("}", 1)[-1] == "tc":
                                cells.append("".join(child.itertext()).strip())
                        if cells:
                            paras.append("| " + " | ".join(cells) + " |")
                    elif tag == "p":
                        txt = "".join(elem.itertext()).strip()
                        if txt:
                            paras.append(txt)
                return "\n".join(paras)[:max_doc_bytes]
        return raw_bytes[:max_doc_bytes].decode("utf-8", errors="replace")

    def read_text_locator(text, locator):
        loc = locator.strip()
        if loc.startswith("regex:"):
            pattern = loc[6:]
            m = re.search(pattern, text, re.MULTILINE)
            if not m:
                return {"status": "missing_locator", "reason": f"Regex {pattern!r} unmatched"}
            txt = (m.group(1) if m.lastindex else m.group(0)).strip()
        else:
            key = loc[4:].strip() if loc.lower().startswith("key:") else loc
            m = re.search(
                rf"(?im)\b{re.escape(key)}\s*[:=]\s*`?(\$?[-+]?\d[\d,]*(?:\.\d+)?)`?",
                text,
            )
            if not m:
                return {"status": "missing_locator", "reason": f"Key {key!r} not found"}
            txt = m.group(1).strip()
        cleaned = txt.replace(",", "").lstrip("$").strip()
        try:
            return {"status": "ok", "number": float(cleaned), "raw": txt}
        except ValueError:
            return {"status": "ok", "text": txt, "raw": txt}

    digests = {}
    sources = {}
    docs = {}

    for item in claims_spec.get("sources", []):
        qid = item["id"]
        pkey = item["path"]
        zmem = item.get("zip_member", "")
        loc = item.get("locator", "")
        raw, digest, err = load_bytes(pkey, zmem)
        dkey = f"{pkey}:{zmem}" if zmem else pkey
        if digest:
            digests[dkey] = digest
        if err or raw is None:
            sources[qid] = {"status": "missing_source", "reason": err or "missing_file"}
            continue
        target_name = zmem if zmem else pkey
        fmt = Path(target_name).suffix.lower().lstrip(".")
        try:
            if fmt == "xlsx":
                sources[qid] = read_xlsx_locator(raw, loc)
            elif fmt == "json":
                sources[qid] = read_json_locator(raw, loc)
            elif fmt in ("csv", "tsv"):
                sources[qid] = read_csv_locator(
                    raw, loc, delimiter="\t" if fmt == "tsv" else ","
                )
            else:
                text = extract_doc_text(raw, fmt)
                sources[qid] = read_text_locator(text, loc) if loc else {
                    "status": "invalid_locator",
                    "reason": "Missing text locator",
                }
        except Exception as exc:  # noqa: BLE001
            sources[qid] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}

    for item in claims_spec.get("docs", []):
        dkey = item["key"]
        pkey = item["path"]
        zmem = item.get("zip_member", "")
        loc = item.get("locator", "")
        raw, digest, err = load_bytes(pkey, zmem)
        if digest:
            digests[dkey] = digest
        if err or raw is None:
            docs[dkey] = {"status": "missing_doc", "reason": err or "missing_file"}
            continue
        target_name = zmem if zmem else pkey
        fmt = Path(target_name).suffix.lower().lstrip(".")
        try:
            if loc and fmt == "xlsx":
                docs[dkey] = read_xlsx_locator(raw, loc)
            elif loc and fmt == "json":
                docs[dkey] = read_json_locator(raw, loc)
            elif loc and fmt in ("csv", "tsv"):
                docs[dkey] = read_csv_locator(
                    raw, loc, delimiter="\t" if fmt == "tsv" else ","
                )
            else:
                docs[dkey] = {"status": "ok", "text": extract_doc_text(raw, fmt)}
        except Exception as exc:  # noqa: BLE001
            docs[dkey] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}

    return {"ok": True, "digests": digests, "sources": sources, "docs": docs}


def _extract_restored_facts(targets):
    import csv
    import hashlib
    import io
    import json
    import math
    import re
    import xml.etree.ElementTree as ET
    import zipfile
    from pathlib import Path

    try:
        import tomllib
    except ImportError:
        tomllib = None

    unit_tokens = {
        "kw": "kW",
        "mw": "MW",
        "w": "W",
        "kwh": "kWh",
        "mwh": "MWh",
        "va": "VA",
        "kva": "kVA",
        "mva": "MVA",
        "var": "var",
        "kvar": "kvar",
        "mvar": "Mvar",
        "v": "V",
        "kv": "kV",
        "a": "A",
        "ka": "kA",
        "ma": "mA",
        "ohm": "ohm",
        "kohm": "kohm",
        "mohm": "mohm",
        "kcmil": "kcmil",
        "mcm": "kcmil",
        "hz": "Hz",
        "gpm": "GPM",
        "gpd": "GPD",
        "mgd": "MGD",
        "cfs": "cfs",
        "gal": "gal",
        "kgal": "kgal",
        "cfm": "CFM",
        "l/s": "L/s",
        "m3/s": "m3/s",
        "m3/h": "m3/h",
        "mpa": "MPa",
        "kpa": "kPa",
        "pa": "Pa",
        "gpa": "GPa",
        "psi": "psi",
        "ksi": "ksi",
        "psf": "psf",
        "ksf": "ksf",
        "plf": "plf",
        "klf": "klf",
        "pcf": "pcf",
        "bar": "bar",
        "kn": "kN",
        "n": "N",
        "mn": "MN",
        "knm": "kN-m",
        "nm": "N-m",
        "kip": "kips",
        "kips": "kips",
        "kg": "kg",
        "g": "g",
        "lb": "lb",
        "lbs": "lbs",
        "ton": "ton",
        "tons": "tons",
        "tr": "TR",
        "hp": "HP",
        "m": "m",
        "mm": "mm",
        "cm": "cm",
        "km": "km",
        "ft": "ft",
        "in": "in",
        "m2": "m2",
        "ft2": "ft2",
        "in2": "in2",
        "in3": "in3",
        "in4": "in4",
        "cm2": "cm2",
        "cm4": "cm4",
        "mm2": "mm2",
        "mm4": "mm4",
        "acre": "acre",
        "acres": "acres",
        "ha": "ha",
        "s": "s",
        "min": "min",
        "hr": "hr",
        "h": "h",
        "degf": "degF",
        "degc": "degC",
        "k": "K",
        "usd": "USD",
        "$": "USD",
        "pct": "%",
        "percent": "%",
        "%": "%",
        "btuh": "Btu/h",
        "mbtuh": "MBtu/h",
        "mbh": "MBH",
    }

    def fmt_num(v):
        if isinstance(v, int) and not isinstance(v, bool):
            return str(v)
        fv = float(v)
        if not math.isfinite(fv):
            return str(v)
        if fv == int(fv) and abs(fv) < 1e15:
            return str(int(fv))
        return f"{fv:.6g}"

    def fmt_kv(key, val):
        k = str(key).strip()
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            v_str = fmt_num(val)
            kl = k.lower()
            if kl in unit_tokens:
                u = k if any(c.isupper() for c in k) else unit_tokens[kl]
                return f"{v_str}%" if u == "%" else f"{v_str} {u}"
            parts = [p for p in re.split(r"[_\-\s]+", k) if p]
            if len(parts) >= 2 and parts[-1].lower() in unit_tokens:
                raw_u = parts[-1]
                u = raw_u if any(c.isupper() for c in raw_u) else unit_tokens[raw_u.lower()]
                return f"{k} = {v_str}%" if u == "%" else f"{k} = {v_str} {u}"
            return f"{k} = {v_str}"
        sval = str(val).strip().replace("\n", " ")
        if len(sval) > 140:
            sval = sval[:137] + "..."
        return f"{k} = {sval}" if k else sval

    def flatten_scalars(obj, prefix="", depth=0, out=None):
        if out is None:
            out = []
        if len(out) >= 20 or depth > 3:
            return out
        if isinstance(obj, dict):
            for k, v in obj.items():
                label = f"{prefix}.{k}" if (prefix and str(k).lower() not in unit_tokens) else str(k)
                if isinstance(v, (dict, list)):
                    flatten_scalars(v, label, depth + 1, out)
                else:
                    out.append(fmt_kv(label, v))
                if len(out) >= 20:
                    break
        elif isinstance(obj, list):
            for idx, v in enumerate(obj[:8]):
                label = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
                if isinstance(v, (dict, list)):
                    flatten_scalars(v, label, depth + 1, out)
                else:
                    out.append(fmt_kv(label, v))
                if len(out) >= 20:
                    break
        else:
            out.append(fmt_kv(prefix, obj))
        return out

    def summarize_bytes(raw, fmt, size):
        if fmt == "json" and size <= 4 * 1024 * 1024:
            parsed = json.loads(raw.decode("utf-8", "replace"))
            items = flatten_scalars(parsed)
            return "; ".join(items) if items else "(empty JSON)"
        if fmt in ("jsonl", "ndjson") and size <= 4 * 1024 * 1024:
            lines = [ln.strip() for ln in raw.decode("utf-8", "replace").splitlines() if ln.strip()]
            if not lines:
                return "(empty JSONL)"
            items = flatten_scalars(json.loads(lines[-1]))
            return "; ".join(items[:12])
        if fmt == "toml" and tomllib is not None and size <= 4 * 1024 * 1024:
            items = flatten_scalars(tomllib.loads(raw.decode("utf-8", "replace")))
            return "; ".join(items) if items else "(empty TOML)"
        if fmt in ("csv", "tsv") and size <= 4 * 1024 * 1024:
            delim = "\t" if fmt == "tsv" else ","
            rows = [
                r
                for r in csv.reader(io.StringIO(raw.decode("utf-8", "replace")), delimiter=delim)
                if any(c.strip() for c in r)
            ]
            if not rows:
                return "(empty CSV)"
            hdr = rows[0]
            parts = []
            for r in rows[1:4]:
                row_pairs = []
                for col, cell in zip(hdr, r, strict=False):
                    cs = cell.strip()
                    if not cs:
                        continue
                    try:
                        num = float(cs.replace(",", ""))
                        row_pairs.append(fmt_kv(col, int(num) if num.is_integer() else num))
                    except ValueError:
                        row_pairs.append(fmt_kv(col, cs))
                if row_pairs:
                    parts.append(", ".join(row_pairs[:8]))
            return " | ".join(parts) if parts else ", ".join(hdr[:8])
        if fmt == "xlsx" and size <= 16 * 1024 * 1024:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                shared = []
                if "xl/sharedStrings.xml" in zf.namelist():
                    sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                    for si in sroot.findall(".//{*}si"):
                        shared.append("".join(t.text or "" for t in si.findall(".//{*}t")))
                sheets = sorted(
                    n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
                )[:2]
                pairs = []
                for sname in sheets:
                    wroot = ET.fromstring(zf.read(sname))
                    for row_el in wroot.findall(".//{*}row"):
                        vals = []
                        for c_el in row_el.findall("{*}c"):
                            ctype = c_el.attrib.get("t", "")
                            v_el = c_el.find("{*}v")
                            is_el = c_el.find("{*}is")
                            if ctype == "s" and v_el is not None and (v_el.text or "").isdigit():
                                idx = int(v_el.text)
                                vals.append(shared[idx] if idx < len(shared) else "")
                            elif ctype == "inlineStr" and is_el is not None:
                                vals.append("".join(t.text or "" for t in is_el.findall(".//{*}t")))
                            elif v_el is not None and v_el.text is not None:
                                vals.append(v_el.text.strip())
                        vals = [v.strip() for v in vals if v and v.strip()]
                        if len(vals) >= 2:
                            try:
                                num = float(vals[1])
                                pairs.append(fmt_kv(vals[0], int(num) if num.is_integer() else num))
                            except ValueError:
                                pairs.append(fmt_kv(vals[0], vals[1]))
                        if len(pairs) >= 12:
                            break
                return "; ".join(pairs) if pairs else f"XLSX ({size} bytes)"
        if fmt == "docx" and size <= 16 * 1024 * 1024:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                if "word/document.xml" in zf.namelist():
                    droot = ET.fromstring(zf.read("word/document.xml"))
                    paras = []
                    for p_el in droot.findall(".//{*}p"):
                        txt = "".join(t.text or "" for t in p_el.findall(".//{*}t")).strip()
                        if txt:
                            paras.append(txt)
                        if len(paras) >= 6:
                            break
                    joined = " ".join(paras)
                    return joined[:360] + ("..." if len(joined) > 360 else "")
        if fmt in ("md", "txt", "xml", "svg", "yaml", "yml") and size <= 2 * 1024 * 1024:
            lines = [ln.strip() for ln in raw.decode("utf-8", "replace").splitlines() if ln.strip()][:6]
            joined = " ".join(lines)
            return joined[:360] + ("..." if len(joined) > 360 else "")
        return f"{fmt or 'binary'} file ({size} bytes)"

    files_out = []
    for name, path in targets.items():
        if path.is_dir():
            root_res = path.resolve()
            dfiles = []
            for f in sorted(path.rglob("*"), key=lambda p: p.relative_to(path).as_posix()):
                rel_parts = f.relative_to(path).parts
                if any(pt.startswith(".") or pt == "__pycache__" for pt in rel_parts):
                    continue
                if f.is_file() and f.resolve().is_relative_to(root_res):
                    dfiles.append((f.relative_to(path).as_posix(), f))
            if not dfiles:
                files_out.append({"path": name, "ok": False, "summary": "empty directory"})
                continue
            tree_h = hashlib.sha256()
            total_sz = 0
            dir_parts = []
            for rel, f in dfiles:
                fsz = f.stat().st_size
                total_sz += fsz
                with f.open("rb") as fh:
                    fsha = hashlib.file_digest(fh, "sha256").hexdigest()
                tree_h.update(f"{rel}\0{fsz}\0{fsha}\n".encode())
                if len(dir_parts) < 8:
                    mfmt = f.suffix.lower().lstrip(".")
                    msum = (
                        summarize_bytes(f.read_bytes(), mfmt, fsz)
                        if 0 < fsz <= 4 * 1024 * 1024
                        else f"{mfmt or 'file'} ({fsz} bytes)"
                    )
                    dir_parts.append(f"{rel}: {msum}")
            files_out.append(
                {
                    "path": name,
                    "sha256": tree_h.hexdigest(),
                    "size": total_sz,
                    "ok": True,
                    "summary": " | ".join(dir_parts),
                }
            )
            continue
        if not path.is_file():
            files_out.append({"path": name, "ok": False, "summary": "missing on disk"})
            continue
        size = path.stat().st_size
        with path.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        fmt = path.suffix.lower().lstrip(".")
        try:
            if fmt == "zip" and size <= 64 * 1024 * 1024 and zipfile.is_zipfile(path):
                mem_parts = []
                with zipfile.ZipFile(path) as zf:
                    for info in [i for i in zf.infolist() if not i.is_dir()][:8]:
                        mfmt = Path(info.filename).suffix.lower().lstrip(".")
                        if info.file_size <= 4 * 1024 * 1024:
                            msum = summarize_bytes(zf.read(info.filename), mfmt, info.file_size)
                            mem_parts.append(f"{info.filename}: {msum}")
                summary = " | ".join(mem_parts) if mem_parts else f"ZIP archive ({size} bytes)"
            else:
                raw = path.read_bytes() if size <= 16 * 1024 * 1024 else b""
                summary = summarize_bytes(raw, fmt, size) if raw else f"{fmt or 'file'} ({size} bytes)"
        except Exception as exc:  # noqa: BLE001
            summary = f"{fmt or 'file'} ({size} bytes; preview error: {type(exc).__name__})"
        files_out.append({"path": name, "sha256": digest, "size": size, "ok": True, "summary": summary})
    return {"ok": True, "files": files_out}


def _checks_main(op, payload):
    import json
    from pathlib import Path

    try:
        d = json.loads(payload)
        if isinstance(d, dict) and d.get("payload_file"):
            pf = Path(d["payload_file"])
            try:
                d = json.loads(pf.read_text("utf-8"))
            finally:
                pf.unlink(missing_ok=True)
        w, c = d["workdir"], Path.cwd()
        t = {n: (c / n[5:] if w == "/app" and n.startswith("/app/") else Path(n)) for n in d["paths"]}
        r = op(t, d["check_spec"], w) if "check_spec" in d else op(t)
    except Exception as e:  # noqa: BLE001
        r = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
    print(json.dumps(r))


def _run_checks_op(targets, check_spec, workdir):
    import ast as _a
    import builtins as bi
    import contextlib as cl
    import hashlib as hl
    import io
    import itertools as it
    import json
    import math as m
    import re as _r
    from pathlib import Path

    P = it.pairwise

    def fin(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and m.isfinite(v)

    def mk(c, ok, a, lm, dt, hd=True, fb=True, op=""):
        if not isinstance(ok, bool):
            dt, ok = f"non-boolean passed={ok!r}", False
        d = {"id": str(c), "passed": ok, "hard": bool(hd), "actual": a, "limit": lm, "detail": str(dt), "file_backed": bool(fb)}
        if op:
            d["op"] = str(op)
        return d

    def d2(p, a, b):
        ux, uy, vx, vy = b[0] - a[0], b[1] - a[1], p[0] - a[0], p[1] - a[1]
        dn = ux * ux + uy * uy
        t = 0.0 if dn <= 1e-18 else max(0.0, min(1.0, (vx * ux + vy * uy) / dn))
        return m.hypot(vx - ux * t, vy - uy * t)

    def x2(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def i2(a, b, c, d, e=1e-9):
        o1, o2, o3, o4 = x2(a, b, c), x2(a, b, d), x2(c, d, a), x2(c, d, b)
        if ((o1 > e and o2 < -e) or (o1 < -e and o2 > e)) and ((o3 > e and o4 < -e) or (o3 < -e and o4 > e)):
            return True
        return any(abs(o) <= e and d2(p, u, w) <= e for o, p, u, w in ((o1, c, a, b), (o2, d, a, b), (o3, a, c, d), (o4, b, c, d)))

    def sd2(a, b, c, d):
        return 0.0 if i2(a, b, c, d) else min(d2(a, c, d), d2(b, c, d), d2(c, a, b), d2(d, a, b))

    def pip(pt, rg, bt=1e-6):
        if any(d2(pt, u, w) <= bt for u, w in P(rg)):
            return False
        x, y, ins = float(pt[0]), float(pt[1]), False
        for (ux, uy), (wx, wy) in P(rg):
            if (uy > y) != (wy > y) and x < ux + (wx - ux) * (y - uy) / (wy - uy):
                ins = not ins
        return ins

    def s2(xs):
        o = []
        for z in xs or ():
            ps = z["points"] if isinstance(z, dict) and "points" in z else z
            if isinstance(ps, (list, tuple)) and len(ps) >= 2 and isinstance(ps[0], (list, tuple)) and len(ps[0]) >= 2 and fin(ps[0][0]):
                for a, b in P(ps):
                    o.append(([float(a[0]), float(a[1])], [float(b[0]), float(b[1])]))
        return o

    def check_network_2d(source_segments, target_segments, max_gap=1e-3, require_internal_connectivity=True, check_id="net2d"):
        s, t, lm = s2(source_segments), s2(target_segments), float(max_gap)
        if not s or not t:
            return mk(check_id, False, None, lm, "missing source_segments or target_segments", op="<=")
        g = min(sd2(a, b, c, d) for a, b in t for c, d in s)
        if require_internal_connectivity and len(t) > 1:
            vs, rm = {0}, set(range(1, len(t)))
            while rm:
                bd, bj = min((sd2(*t[i], *t[j]), j) for i in vs for j in rm)
                g = max(g, bd)
                vs.add(bj)
                rm.remove(bj)
        return mk(check_id, bool(g <= lm + 1e-9), round(g, 6), lm, f"gap={g:.4f} vs {lm:.4f}", op="<=")

    def check_polygon_exclusion(polylines, exclusion_polygons, allow_boundary_touch=False, boundary_tol=1e-6, samples=16, check_id="poly2d"):
        del samples
        bad, hs, hp = [], False, False
        for li, ln in enumerate(polylines or ()):
            lid = ln.get("id", f"L{li}") if isinstance(ln, dict) else f"L{li}"
            sgs = s2([ln.get("points", ln) if isinstance(ln, dict) else ln])
            hs = hs or bool(sgs)
            for pi, py in enumerate(exclusion_polygons or ()):
                pid = py.get("id", f"P{pi}") if isinstance(py, dict) else f"P{pi}"
                pl = list(py.get("polygon", py) if isinstance(py, dict) else py)
                if len(pl) < 3:
                    continue
                hp, rg, hit = True, (pl if pl[0] == pl[-1] else pl + [pl[0]]), None
                for a, b in sgs:
                    ux, uy = b[0] - a[0], b[1] - a[1]
                    dn, ts = ux * ux + uy * uy, [0.0, 1.0]
                    for v, w in P(rg):
                        wx, wy = w[0] - v[0], w[1] - v[1]
                        cr = ux * wy - uy * wx
                        if abs(cr) > 1e-12:
                            t = ((v[0] - a[0]) * wy - (v[1] - a[1]) * wx) / cr
                            u = ((v[0] - a[0]) * uy - (v[1] - a[1]) * ux) / cr
                            if -1e-7 <= t <= 1 + 1e-7 and -1e-7 <= u <= 1 + 1e-7:
                                ts.append(max(0.0, min(1.0, t)))
                        if dn > 1e-18:
                            for p0 in (v, w):
                                if d2(p0, a, b) <= max(boundary_tol, 1e-7):
                                    ts.append(max(0.0, min(1.0, ((p0[0] - a[0]) * ux + (p0[1] - a[1]) * uy) / dn)))
                    ts = sorted(set(ts))
                    qs = [a, b] + [[a[0] + ux * 0.5 * (t0 + t1), a[1] + uy * 0.5 * (t0 + t1)] for t0, t1 in P(ts) if t1 - t0 > 1e-8]
                    hit = next((q for q in qs if pip(q, rg, boundary_tol)), None)
                    if hit is None and not allow_boundary_touch and any(i2(a, b, v, w, boundary_tol) or d2(a, v, w) <= boundary_tol or d2(b, v, w) <= boundary_tol for v, w in P(rg)):
                        hit = [a[0] + ux * ts[min(1, len(ts) - 1)], a[1] + uy * ts[min(1, len(ts) - 1)]]
                    if hit is not None:
                        bad.append(f"{lid}->{pid}@({hit[0]:.2f},{hit[1]:.2f})")
                        break
        if not hs or not hp:
            return mk(check_id, False, None, 0, "missing polylines or exclusion_polygons", op="<=")
        return mk(check_id, not bad, len(bad), 0, "0 violations" if not bad else "; ".join(bad[:6]), op="<=")

    def check_solid_3d_clashes(segments, joint_face_tol=1e-3, cross_service_clearance=0.0, check_id="clash3d"):
        sgs, bxs, bad = list(segments or ()), [], []
        if not sgs:
            return mk(check_id, False, None, 0, "missing segments")
        for idx, g in enumerate(sgs):
            if not isinstance(g, dict) or "start" not in g or "end" not in g:
                return mk(check_id, False, None, 0, f"invalid segment {idx}")
            s, e = [float(v) for v in g["start"]], [float(v) for v in g["end"]]
            if len(s) != 3 or len(e) != 3 or m.dist(s, e) <= 1e-9:
                return mk(check_id, False, None, 0, f"degenerate segment {g.get('id', idx)}")
            has_d = "diameter" in g and fin(g["diameter"]) and float(g["diameter"]) > 0
            has_wh = "width" in g and "height" in g and fin(g["width"]) and fin(g["height"]) and float(g["width"]) > 0 and float(g["height"]) > 0
            if not (has_d or has_wh):
                return mk(check_id, False, None, 0, f"missing solid dimensions on {g.get('id', idx)}")
            hw = float(g["width"] if has_wh else g["diameter"]) / 2.0
            hh = float(g["height"] if has_wh else g["diameter"]) / 2.0
            dx, dy, dz = abs(e[0] - s[0]), abs(e[1] - s[1]), abs(e[2] - s[2])
            px, py, pz = (hw, hh, 0.0) if (dz > max(dx, dy) and max(dx, dy) <= 1e-6) else ((0.0, hw, hh) if dx >= dy else (hw, 0.0, hh))
            bxs.append(([min(s[0], e[0]) - px, min(s[1], e[1]) - py, min(s[2], e[2]) - pz], [max(s[0], e[0]) + px, max(s[1], e[1]) + py, max(s[2], e[2]) + pz]))
        for i, si in enumerate(sgs):
            vi, ci, (li, hi) = str(si.get("service", "d")), float(si.get("clearance", 0.0)), bxs[i]
            for j in range(i + 1, len(sgs)):
                sj = sgs[j]
                sm = vi == str(sj.get("service", "d"))
                rc = 0.0 if sm else max(float(cross_service_clearance), ci, float(sj.get("clearance", 0.0)))
                ov = [min(hi[k], bxs[j][1][k]) - max(li[k], bxs[j][0][k]) + rc for k in range(3)]
                if all(v > (float(joint_face_tol) if sm else 1e-6) for v in ov):
                    bad.append(f"{si.get('id', i)} x {sj.get('id', j)} ({'same-service solid overlap' if sm else 'cross-service clash'}, pen={min(ov):.4f})")
        return mk(check_id, not bad, len(bad), 0, "ok" if not bad else "; ".join(bad[:6]), op="<=")

    def d3(p, a, b):
        u, v = [b[k] - a[k] for k in range(3)], [p[k] - a[k] for k in range(3)]
        dn = sum(x * x for x in u)
        t = 0.0 if dn <= 1e-18 else max(0.0, min(1.0, sum(v[k] * u[k] for k in range(3)) / dn))
        return m.sqrt(sum((v[k] - u[k] * t) ** 2 for k in range(3)))

    def check_reach_coverage(segments, reach, min_coverage=0.80, groups=None, services=None, mandatory_targets=None, check_id="reach"):
        by = {}
        for s in segments or ():
            by.setdefault(str(s.get("service", "d")), []).append(([float(v) for v in s["start"]], [float(v) for v in s["end"]]))
        srvs, gr, mn, rl, clm = list(services or sorted(by)), dict(groups or {}), list(mandatory_targets or ()), float(reach), float(min_coverage)
        if not by or not srvs or (not gr and not mn):
            return mk(check_id, False, 0.0, clm, "missing routing segments or consumer targets", op=">=")
        bad, mc = [], 1.0
        for gn, gps in sorted(gr.items()):
            pts = [[float(v) for v in (p["point"] if isinstance(p, dict) else p)] for p in (gps or ())]
            if not pts:
                mc = 0.0
                bad.append(f"empty {gn}")
                continue
            for sv in srvs:
                ss = by.get(sv) or ()
                cv = sum(1 for pt in pts if ss and min(d3(pt, a, b) for a, b in ss) <= rl + 1e-9) / float(len(pts))
                mc = min(mc, cv)
                if cv + 1e-9 < clm:
                    bad.append(f"{gn}:{sv}={cv:.3f}<{clm:.3f}")
        for tg in mn:
            ss = by.get(str(tg.get("service", srvs[0]))) or ()
            dt = min((d3([float(v) for v in tg["point"]], a, b) for a, b in ss), default=m.inf)
            if dt > rl + 1e-9:
                bad.append(f"unreached {tg.get('id', 'target')} ({dt:.3f})")
        return mk(check_id, not bad, round(mc, 4), clm, "ok" if not bad else "; ".join(bad[:6]), op=">=")

    def check_schedule_envelope(scenarios, schedule_values=None, reported_governing=None, direction="max", rel_tol=1e-3, abs_tol=1e-6, required_metrics=None, check_id="sched"):
        sc = dict(scenarios or {})
        has_sv = schedule_values is not None
        svd = dict(schedule_values or {})
        rg = reported_governing if isinstance(reported_governing, dict) else {}
        gm = str(rg.get("metric") or "")
        if not sc or any(not isinstance(v, dict) or not v for v in sc.values()) or (not has_sv and not gm):
            return mk(check_id, False, None, 0, "missing scenarios or schedule", op="<=")
        bad, rt, at = [], float(rel_tol), float(abs_tol)
        s_cols = set().union(*(v.keys() for v in sc.values() if isinstance(v, dict)))
        req_m = set(required_metrics or ()) | s_cols | ({gm} if gm else set())
        if has_sv:
            sv_cols = set().union(*(v.keys() for v in svd.values() if isinstance(v, dict)))
            rks = req_m | sv_cols
            if not svd or not sv_cols or not rks:
                return mk(check_id, False, None, 0, "empty schedule rows", op="<=")
            for sn in sorted(set(sc) | set(svd)):
                rv = svd.get(sn)
                if sn not in sc or not isinstance(rv, dict) or not rv or not (rks <= set(rv)):
                    bad.append(f"incomplete {sn}")
                    continue
                for k in sorted(rks):
                    if k not in sc[sn] or not fin(sc[sn][k]) or not fin(rv[k]) or not m.isclose(float(sc[sn][k]), float(rv[k]), rel_tol=rt, abs_tol=at):
                        bad.append(f"{sn}.{k}")
        if gm:
            prs = [(sn, float(v[gm])) for sn, v in sc.items() if gm in v and fin(v[gm])]
            if len(prs) < len(sc):
                bad.append(f"missing {gm}")
            else:
                ts, tv = (min if str(direction).lower() == "min" else max)(prs, key=lambda z: z[1])
                if "value" in rg and (not fin(rg["value"]) or not m.isclose(tv, float(rg["value"]), rel_tol=rt, abs_tol=at)):
                    bad.append(f"gov!={tv:.4g}")
                if rg.get("scenario") and not m.isclose(tv, dict(prs).get(str(rg["scenario"]), m.nan), rel_tol=rt, abs_tol=at):
                    bad.append(f"case!={ts}")
        return mk(check_id, not bad, len(bad), 0, "ok" if not bad else "; ".join(bad[:6]), op="<=")

    def check_inventory(source_counts, modeled_counts, check_id="inv"):
        s, md = dict(source_counts or {}), dict(modeled_counts or {})
        if not s:
            return mk(check_id, False, None, 0, "missing source_counts", op="<=")
        bad = [f"{k}:{md.get(k, 0)}!={s.get(k, 0)}" for k in sorted(set(s) | set(md)) if md.get(k, 0) != s.get(k, 0)]
        return mk(check_id, not bad, len(bad), 0, "ok" if not bad else "; ".join(bad[:6]), op="<=")

    def rp(sp):
        c = Path.cwd()
        return (c / sp[5:]) if (workdir == "/app" and sp.startswith("/app/")) else (Path(sp) if Path(sp).is_absolute() else (c / sp))

    def ht(p):
        if p.is_dir():
            rr, h = p.resolve(), hl.sha256()
            for f in sorted(p.rglob("*"), key=lambda z: z.relative_to(p).as_posix()):
                if not any(q.startswith(".") or q == "__pycache__" for q in f.relative_to(p).parts) and f.is_file() and f.resolve().is_relative_to(rr):
                    h.update(f"{f.relative_to(p).as_posix()}\0{f.stat().st_size}\0{hl.sha256(f.read_bytes()).hexdigest()}\n".encode())
            return h.hexdigest()
        return hl.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing"

    dg = {k: ht(p) for k, p in targets.items()}
    ex_roots = [p.resolve() for p in targets.values() if p.exists()]
    lcl = locals()
    fns = (
        ("network_2d_connectivity", "check_network_2d"),
        ("polyline_polygon_exclusion", "check_polygon_exclusion"),
        ("solid_3d_clash_and_joints", "check_solid_3d_clashes"),
        ("point_to_network_reach_coverage", "check_reach_coverage"),
        ("schedule_and_envelope_agreement", "check_schedule_envelope"),
        ("equipment_inventory_reconciliation", "check_inventory"),
    )
    ks = {k: lcl[n] for k, n in fns if n in lcl}
    hs = {n: lcl[n] for _, n in fns if n in lcl}
    out, seen_fail_ids, sc_srcs = [], set(), {}
    def run_custom(ent, c0, bl_lims):
        cd, sp, fz = str(ent.get("python_code") or "").strip(), str(ent.get("script_path") or "").strip(), ent.get("_frozen_script_code")
        src_exec, src_lbl = cd, "<chk>"
        if not cd:
            sp_p = rp(sp) if sp else Path("<script>")
            src_lbl = str(sp_p)
            if isinstance(fz, str) and fz:
                src_exec = fz
            else:
                try:
                    src_exec = sp_p.read_text("utf-8")
                    sc_srcs[c0] = src_exec
                except Exception as e:  # noqa: BLE001
                    out.append(mk(c0, False, None, None, f"{type(e).__name__}: {e}", fb=False))
                    return
        c_true, a_ops = False, set()
        with cl.suppress(SyntaxError, ValueError):
            for nd in _a.walk(_a.parse(src_exec)):
                if isinstance(nd, _a.Dict):
                    ks_d = [k.value if isinstance(k, _a.Constant) else None for k in nd.keys]
                    if "passed" in ks_d and "op" not in ks_d:
                        pv = nd.values[ks_d.index("passed")]
                        if isinstance(pv, _a.Constant) and pv.value is True:
                            c_true = True
                        elif isinstance(pv, _a.Compare) and len(pv.ops) == 1:
                            om = {_a.LtE: "<=", _a.Lt: "<", _a.GtE: ">=", _a.Gt: ">", _a.Eq: "==", _a.NotEq: "!="}
                            if type(pv.ops[0]) in om:
                                a_ops.add(om[type(pv.ops[0])])
        bf, touched = io.StringIO(), []
        orig_open, orig_iopen, orig_popen = bi.open, io.open, Path.open

        class _RP:
            def __init__(s, fh, ok_p, tr):
                s._f, s._p, s._t = fh, ok_p, tr

            def _hit(s, d):
                if s._p and d:
                    s._t.append(s._p)
                return d

            def read(s, *a, **k):
                return s._hit(s._f.read(*a, **k))

            def readline(s, *a, **k):
                return s._hit(s._f.readline(*a, **k))

            def readlines(s, *a, **k):
                return s._hit(s._f.readlines(*a, **k))

            def readinto(s, b0):
                n0 = s._f.readinto(b0)
                if s._p and n0:
                    s._t.append(s._p)
                return n0

            def __iter__(s):
                for ln in s._f:
                    s._hit(ln)
                    yield ln

            def __next__(s):
                return s._hit(next(s._f))

            def __enter__(s):
                s._f.__enter__()
                return s

            def __exit__(s, *a):
                return s._f.__exit__(*a)

            def __getattr__(s, k):
                return getattr(s._f, k)

        def _tag(fp):
            with cl.suppress(OSError, TypeError, ValueError):
                rp0 = Path(fp).resolve()
                if any(rp0 == rt or rp0.is_relative_to(rt) for rt in ex_roots):
                    return str(rp0)
            return ""

        def _wopen(file, *a, _fn=orig_open, _t=touched, _tg=_tag, _rp=_RP, **k):
            return _rp(_fn(file, *a, **k), _tg(file), _t)

        def _wpopen(self_p, *a, _fn=orig_popen, _t=touched, _tg=_tag, _rp=_RP, **k):
            return _rp(_fn(self_p, *a, **k), _tg(self_p), _t)

        ns = {"__name__": "__main__" if sp and not cd else "__ple_check__", "__file__": src_lbl, "CHECKS": [], "ple_checks": type("P", (), {k: staticmethod(v) for k, v in hs.items()}), **hs}
        try:
            bi.open, io.open, Path.open = _wopen, _wopen, _wpopen
            with cl.redirect_stdout(bf):
                exec(compile(src_exec, src_lbl, "exec"), ns)  # noqa: S102
        except Exception as e:  # noqa: BLE001
            out.append(mk(c0, False, None, None, f"{type(e).__name__}: {e}", fb=False))
            return
        finally:
            bi.open, io.open, Path.open = orig_open, orig_iopen, orig_popen
        col, tx = list(ns.get("CHECKS") or ()), bf.getvalue().strip()
        if not col and tx:
            with cl.suppress(ValueError):
                pr = json.loads(tx.splitlines()[-1].strip())
                col = pr["checks"] if (isinstance(pr, dict) and isinstance(pr.get("checks"), list)) else (pr if isinstance(pr, list) else ([pr] if isinstance(pr, dict) and "passed" in pr else []))
        if not col:
            out.append(mk(c0, False, None, None, f"no structured CHECKS entry emitted{': ' + tx[-140:] if tx else ''}", fb=False))
            return
        v_ops = {"<=", "<", ">=", ">", "==", "!="}
        for ki, co in enumerate(col):
            if not isinstance(co, dict):
                out.append(mk(f"{c0}_{ki}", False, None, None, "non-dict CHECKS entry", fb=False))
                continue
            raw_id = str(co.get("id") or co.get("check_id") or "").strip()
            cid_use = raw_id or f"{c0}_{ki}"
            ok_v, act_v, lim_v = co.get("passed"), co.get("actual"), co.get("limit")
            op_v = str(co.get("op") or "").strip()
            det_s = str(co.get("detail") or "")
            if not raw_id or not isinstance(ok_v, bool) or not fin(act_v) or not fin(lim_v):
                det_bad = f"non-boolean passed={ok_v!r}" if not isinstance(ok_v, bool) else "incomplete check evidence: requires id, bool passed, and finite numeric actual and limit"
                out.append(mk(cid_use, False, act_v, lim_v, det_bad, co.get("hard", True), fb=False))
                continue
            if ex_roots and not touched:
                out.append(mk(cid_use, False, act_v, lim_v, "custom check did not read any bytes from current deliverable file", co.get("hard", True), fb=False))
                continue
            if op_v and op_v not in v_ops:
                out.append(mk(cid_use, False, act_v, lim_v, f"invalid comparison op={op_v!r}", co.get("hard", True), fb=bool(touched)))
                continue
            if not op_v and c_true:
                out.append(mk(cid_use, False, act_v, lim_v, "constant passed=True requires explicit op ('<=', '>=', '==', '<', '>')", co.get("hard", True), fb=bool(touched)))
                continue
            txt_l = f"{cid_use} {det_s}".lower()
            has_up = bool(_r.search(r"\b(?:max|maximum|gap|clash|overlap|error|drop|violat|exceed|at\s+most)\b", txt_l))
            has_lo = bool(_r.search(r"\b(?:min|minimum|reach|coverage|savings|at\s+least)\b", txt_l))
            op_use = op_v or (next(iter(a_ops)) if len(a_ops) == 1 else ("<=" if (has_up and not has_lo) else (">=" if (has_lo and not has_up) else "==")))
            if (op_v in (">=", ">") and has_up and not has_lo) or (op_v in ("<=", "<") and has_lo and not has_up):
                out.append(mk(cid_use, False, act_v, lim_v, f"comparison op {op_v!r} contradicts bound direction in {cid_use!r}", co.get("hard", True), fb=bool(touched), op=op_v))
                continue
            af, lf = float(act_v), float(lim_v)
            if cid_use in bl_lims:
                b_op, b_lf = bl_lims[cid_use]
                b_f = float(b_lf)
                if (b_op in ("<=", "<") and lf > b_f + 1e-9) or (b_op in (">=", ">") and lf < b_f - 1e-9) or (b_op == "==" and not m.isclose(lf, b_f, rel_tol=1e-6, abs_tol=1e-7)):
                    out.append(mk(cid_use, False, act_v, lim_v, f"registered limit {b_f} cannot be loosened to {lf}", co.get("hard", True), fb=bool(touched), op=op_use))
                    continue
            calc_ok = (af <= lf + 1e-5) if op_use == "<=" else ((af < lf + 1e-7) if op_use == "<" else ((af >= lf - 1e-5) if op_use == ">=" else ((af > lf - 1e-7) if op_use == ">" else (m.isclose(af, lf, rel_tol=1e-3, abs_tol=1e-5) if op_use == "==" else (not m.isclose(af, lf, rel_tol=1e-6, abs_tol=1e-7))))))
            if ok_v and not calc_ok:
                out.append(mk(cid_use, False, act_v, lim_v, f"recomputed {af} {op_use} {lf} is False", co.get("hard", True), fb=bool(touched), op=op_use))
            else:
                out.append(mk(cid_use, ok_v, act_v, lim_v, det_s, co.get("hard", True), fb=bool(touched or not ex_roots), op=op_use))

    for ent in check_spec.get("entries") or ():
        c0, rd0 = str(ent.get("check_id") or "custom"), ent.get("registered_digests")
        bl_lims = ent.get("_baseline_limits") if isinstance(ent.get("_baseline_limits"), dict) else {}
        for bi_i, b in enumerate(ent.get("builtin_checks") or ()):
            if not isinstance(b, dict):
                out.append(mk(f"{c0}_{bi_i}", False, None, None, "non-object check", fb=False))
                continue
            bc = str(b.get("check_id") or b.get("id") or f"{c0}_{bi_i}")
            brd = b.get("_reg_digests") if isinstance(b.get("_reg_digests"), dict) else (rd0 if isinstance(rd0, dict) else None)
            bstl = b.get("_is_static_literal", not bool(b.get("data_path")))
            if bstl and brd and dg != brd:
                out.append(mk(bc, False, None, None, "stale static literal check invalidated after deliverable change; re-read current files", b.get("hard", True), fb=False))
                continue
            fn = ks.get(str(b.get("kind") or b.get("type") or ""))
            if fn is None:
                out.append(mk(bc, False, None, None, "unknown kind", b.get("hard", True), fb=False))
                continue
            mg, has_dp = dict(b), bool(b.get("data_path"))
            if has_dp:
                try:
                    ld = json.loads(rp(str(b["data_path"])).read_text("utf-8"))
                    if not isinstance(ld, dict) or not ld:
                        out.append(mk(bc, False, None, None, "data_path must hold a non-empty JSON object", b.get("hard", True), fb=False))
                        continue
                    dups = sorted(k for k in ld if k in b and k not in ("kind", "type", "hard", "id", "check_id", "data_path", "_reg_digests", "_is_static_literal"))
                    if dups:
                        out.append(mk(bc, False, None, None, f"conflicting inline and data_path fields: {','.join(dups)}", b.get("hard", True), fb=False))
                        continue
                    mg.update(ld)
                except Exception as e:  # noqa: BLE001
                    out.append(mk(bc, False, None, None, f"data_path error: {e}", b.get("hard", True), fb=False))
                    continue
            kw = {k: v for k, v in mg.items() if k not in ("kind", "type", "hard", "id", "data_path", "_reg_digests", "_is_static_literal")}
            kw.setdefault("check_id", bc)
            try:
                r = fn(**kw)
            except Exception as e:  # noqa: BLE001
                r = mk(bc, False, None, None, f"{type(e).__name__}: {e}")
            if "hard" in b:
                r["hard"] = bool(b["hard"])
            r["file_backed"] = bool(has_dp or not ex_roots)
            out.append(r)
        if ent.get("python_code") or ent.get("script_path") or ent.get("_frozen_script_code"):
            run_custom(ent, c0, bl_lims)
    for idx_c, item_c in enumerate(out):
        if item_c.get("hard", True) and not item_c.get("passed"):
            seen_fail_ids.add(item_c["id"])
        elif item_c["id"] in seen_fail_ids:
            item_c["id"] = f"{item_c['id']}__dup_{idx_c}"
    fh = [f"{c['id']}: {c['detail']}" for c in out if c.get("hard", True) and not c.get("passed")]
    res_d = {"ok": not fh and bool(out), "digests": dg, "checks": out, "failed_hard": fh}
    if sc_srcs:
        res_d["script_sources"] = sc_srcs
    return res_d


def _workspace_recon_op(_targets):
    import importlib.util
    import struct
    from pathlib import Path

    def img_dims(p):
        try:
            head = p.open("rb").read(4096)
        except OSError:
            return ""
        if head.startswith(b"\x89PNG\r\n\x1a\n") and len(head) >= 24 and head[12:16] == b"IHDR":
            w, h = struct.unpack(">II", head[16:24])
            return f"{w}x{h}px"
        if head.startswith(b"\xff\xd8\xff"):
            idx = 2
            while idx + 9 < len(head):
                if head[idx] != 0xFF:
                    idx += 1
                    continue
                marker = head[idx + 1]
                if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    h, w = struct.unpack(">HH", head[idx + 5 : idx + 9])
                    return f"{w}x{h}px"
                if marker in (0xD8, 0xD9) or idx + 4 > len(head):
                    break
                seg_len = struct.unpack(">H", head[idx + 2 : idx + 4])[0]
                idx += 2 + max(2, seg_len)
        return ""

    cwd = Path.cwd()
    files = []
    images = []
    for p in sorted(cwd.rglob("*"), key=lambda x: x.relative_to(cwd).as_posix()):
        rel_parts = p.relative_to(cwd).parts
        if len(rel_parts) > 5 or any(pt.startswith(".") or pt in ("__pycache__", "node_modules", ".venv") for pt in rel_parts):
            continue
        if not p.is_file():
            continue
        rel = p.relative_to(cwd).as_posix()
        sz = p.stat().st_size
        suf = p.suffix.lower()
        dim = img_dims(p) if suf in (".png", ".jpg", ".jpeg", ".webp", ".gif") else ""
        entry = f"{rel} ({sz} B{', ' + dim if dim else ''})"
        if len(files) < 48:
            files.append(entry)
        if suf in (".png", ".jpg", ".jpeg", ".webp", ".gif") and len(images) < 24:
            images.append(f"{rel}{f' [{dim}]' if dim else ''}")

    pkgs = [
        mod
        for mod in (
            "numpy",
            "scipy",
            "pandas",
            "openpyxl",
            "pypdf",
            "pymupdf",
            "docx",
            "pptx",
            "reportlab",
            "ifcopenshell",
            "ezdxf",
            "shapely",
            "trimesh",
            "PIL",
            "cv2",
        )
        if importlib.util.find_spec(mod) is not None
    ]
    return {"ok": True, "files": files, "images": images, "packages": pkgs}


_COMPACT_SRC_CACHE: dict[Any, str] = {}
_CHECK_KIND_TO_HELPERS: dict[str, set[str]] = {
    "network_2d_connectivity": {"check_network_2d", "s2", "sd2", "i2", "x2", "d2"},
    "polyline_polygon_exclusion": {"check_polygon_exclusion", "s2", "pip", "i2", "x2", "d2"},
    "solid_3d_clash_and_joints": {"check_solid_3d_clashes"},
    "point_to_network_reach_coverage": {"check_reach_coverage", "d3"},
    "schedule_and_envelope_agreement": {"check_schedule_envelope"},
    "equipment_inventory_reconciliation": {"check_inventory"},
}
_PRUNABLE_CHECK_HELPERS = frozenset({"run_custom"}).union(*_CHECK_KIND_TO_HELPERS.values())


def _minify_python_tokens(src: str) -> str:
    """Strips optional horizontal whitespace while preserving Python AST semantics."""
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    out: list[str] = []
    ind = 0
    at_bol = True
    prev_val = ""
    prev_type = -1
    for tok_type, tok_str, _, _, _ in toks:
        if tok_type in (tokenize.COMMENT, tokenize.ENCODING, tokenize.ENDMARKER):
            continue
        if tok_type == tokenize.INDENT:
            ind += 1
            continue
        if tok_type == tokenize.DEDENT:
            ind = max(0, ind - 1)
            continue
        if tok_type in (tokenize.NEWLINE, tokenize.NL):
            if not at_bol:
                out.append("\n")
                at_bol = True
            prev_val = ""
            prev_type = tok_type
            continue
        if at_bol:
            if ind:
                out.append(" " * ind)
            at_bol = False
        else:
            p_alnum = bool(prev_val) and (prev_val[-1].isalnum() or prev_val[-1] == "_")
            c_alnum = bool(tok_str) and (tok_str[0].isalnum() or tok_str[0] == "_")
            if (
                (p_alnum and c_alnum)
                or (prev_type == tokenize.NUMBER and tok_str[:1] in (".", "e", "E"))
                or (prev_val in ("+", "-") and tok_str == prev_val)
            ):
                out.append(" ")
        out.append(tok_str)
        prev_val = tok_str
        prev_type = tok_type
    return "".join(out)


def _compact_fn_source(fn: Any, keep_helpers: frozenset[str] | None = None) -> str:
    key = (fn, keep_helpers)
    cached = _COMPACT_SRC_CACHE.get(key)
    if cached is None:
        tree = ast.parse(inspect.getsource(fn))
        if keep_helpers is not None and tree.body and isinstance(tree.body[0], ast.FunctionDef):
            fn_node = tree.body[0]
            fn_node.body = [
                stmt
                for stmt in fn_node.body
                if not (
                    isinstance(stmt, ast.FunctionDef)
                    and stmt.name in _PRUNABLE_CHECK_HELPERS
                    and stmt.name not in keep_helpers
                )
            ]
        unparsed = ast.unparse(tree)
        shrunk = re.sub(
            r"(?m)^( +)", lambda m: " " * (len(m.group(1)) // 4), unparsed
        )
        cached = _minify_python_tokens(shrunk)
        ast.parse(cached)
        _COMPACT_SRC_CACHE[key] = cached
    return cached


def _needed_check_helpers(payload: str) -> frozenset[str] | None:
    try:
        data = json.loads(payload)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("payload_file"):
        return None
    spec = data.get("check_spec")
    if not isinstance(spec, dict):
        return None
    entries = spec.get("entries") or ()
    needed: set[str] = set()
    helper_map = {
        "check_network_2d": _CHECK_KIND_TO_HELPERS["network_2d_connectivity"],
        "check_polygon_exclusion": _CHECK_KIND_TO_HELPERS["polyline_polygon_exclusion"],
        "check_solid_3d_clashes": _CHECK_KIND_TO_HELPERS["solid_3d_clash_and_joints"],
        "check_reach_coverage": _CHECK_KIND_TO_HELPERS["point_to_network_reach_coverage"],
        "check_schedule_envelope": _CHECK_KIND_TO_HELPERS["schedule_and_envelope_agreement"],
        "check_inventory": _CHECK_KIND_TO_HELPERS["equipment_inventory_reconciliation"],
    }
    for ent in entries:
        if not isinstance(ent, dict):
            return None
        sc_p = str(ent.get("script_path") or "").strip()
        fz_c = str(ent.get("_frozen_script_code") or "").strip()
        if sc_p and not fz_c:
            return None
        py_code = str(ent.get("python_code") or "").strip() or fz_c
        if py_code:
            needed.add("run_custom")
            if any(tok in py_code for tok in ("getattr", "globals", "__dict__")):
                return None
            for hname, hset in helper_map.items():
                if hname in py_code:
                    needed |= hset
        for b in ent.get("builtin_checks") or ():
            if not isinstance(b, dict):
                continue
            kind = str(b.get("kind") or b.get("type") or "")
            if kind in _CHECK_KIND_TO_HELPERS:
                needed |= _CHECK_KIND_TO_HELPERS[kind]
    return frozenset(needed)


def _build_remote_python_cmd(operation: Any, payload: str) -> str:
    runner = _checks_main if operation in (_run_checks_op, _workspace_recon_op) else _container_main
    keep = _needed_check_helpers(payload) if operation is _run_checks_op else None
    source = (
        _compact_fn_source(operation, keep_helpers=keep)
        + "\n"
        + _compact_fn_source(runner)
        + f"\n{runner.__name__}({operation.__name__},{payload!r})"
    ).encode("utf-8")
    # Compress large operations with a single ASCII base64 layer to stay well
    # under Windows cmd.exe's 8,191-character command-line ceiling.
    if len(source) > 1200:
        z_packed = base64.b64encode(zlib.compress(source, level=9, wbits=-15)).decode("ascii")
        z_cmd = (
            '-c "import base64,zlib;'
            f" exec(zlib.decompress(base64.b64decode('{z_packed}'),-15).decode())\""
        )
        l_packed = base64.b64encode(
            lzma.compress(source, format=lzma.FORMAT_ALONE, preset=9)
        ).decode("ascii")
        l_cmd = (
            '-c "import base64,lzma;'
            f" exec(lzma.decompress(base64.b64decode('{l_packed}')).decode())\""
        )
        return l_cmd if len(l_cmd) < len(z_cmd) else z_cmd
    encoded = base64.b64encode(source).decode("ascii")
    return f'''-c "import base64; exec(base64.b64decode('{encoded}').decode('utf-8'))"'''


async def _execute(session: Any, state: GuardState, operation: Any, paths: Any = (), **fields: Any) -> dict[str, Any]:
    """Send one standalone operation. Read-only inspections need no scratch directory."""
    read_only_ops = (_audit, _inspect_claims, _extract_restored_facts, _run_checks_op, _workspace_recon_op)
    payload = json.dumps(
        {
            "session_id": None if operation in read_only_ops else state.session_id,
            "workdir": state.workdir,
            "paths": list(paths),
            **fields,
        }
    )
    command = _build_remote_python_cmd(operation, payload)
    if len("python3 " + command) >= 6200 and hasattr(session, "write_file"):
        safe_sid = re.sub(r"[^A-Za-z0-9_.-]", "_", state.session_id or "tmp")
        staged_name = f"ple_payload_{safe_sid}_{uuid.uuid4().hex[:8]}.json"
        staged_path = (
            f"/tmp/{staged_name}"
            if state.workdir.startswith("/")
            else str(pathlib.Path(tempfile.gettempdir()) / staged_name)
        )
        runner = _checks_main if operation in (_run_checks_op, _workspace_recon_op) else _container_main
        full_src = (
            _compact_fn_source(operation)
            + "\n"
            + _compact_fn_source(runner)
            + f"\n{runner.__name__}({operation.__name__},_PLE_BUNDLE['payload'])"
        )
        bundle_json = json.dumps({"code": full_src, "payload": payload})
        try:
            await session.write_file(staged_path, bundle_json)
            stub = (
                "import json,pathlib,tempfile;"
                f"_p=pathlib.Path({staged_path!r});"
                "_p=_p if _p.exists() else pathlib.Path(tempfile.gettempdir())/_p.name;"
                "_PLE_BUNDLE=json.loads(_p.read_text('utf-8'));"
                "_p.unlink(missing_ok=True);"
                "exec(_PLE_BUNDLE['code'])"
            ).encode()
            b64_stub = base64.b64encode(stub).decode("ascii")
            command = f'''-c "import base64; exec(base64.b64decode('{b64_stub}').decode('utf-8'))"'''
        except Exception as exc:  # noqa: BLE001
            staged_path = str(exc)[:0]
    response = await session.exec("python3 " + command)
    if response.get("exit_code") in (127, 9009):
        response = await session.exec("python " + command)
    output = response.get("output", "").strip()
    if response.get("timed_out"):
        return {"ok": False, "reason": "Container command timed out"}
    if response.get("truncated"):
        return {"ok": False, "reason": "Container output truncated"}
    if response.get("exit_code") or not response.get("ok", True):
        return {
            "ok": False,
            "reason": response.get("error") or output[-500:] or "Container command failed",
        }
    try:
        result = json.loads(output.splitlines()[-1])
        if isinstance(result, dict) and isinstance(result.get("ok"), bool):
            return result
    except (IndexError, ValueError):
        pass
    return {"ok": False, "reason": "Invalid container response"}


async def audit_deliverables_direct(
    session: Any, state: GuardState, paths: list[str] | None = None
) -> dict[str, Any]:
    targets = _resolve_paths(state, paths or state.deliverables)
    if targets:
        result = await _execute(session, state, _audit, targets)
        if "checked" not in result:
            result = {
                "ok": False,
                "checked": [],
                "issues": [result["reason"]],
                "warnings": [],
                "skipped": [],
            }
        else:
            result.setdefault("warnings", [])
            result.setdefault("skipped", [])
    else:
        result = {"ok": True, "checked": [], "issues": [], "warnings": [], "skipped": []}
    state.last_audit = result
    return result


async def snapshot_incumbent_direct(
    session: Any, state: GuardState, paths: list[str] | None = None
) -> dict[str, Any]:
    audit = await audit_deliverables_direct(session, state, paths)
    if not audit["ok"] or not audit["checked"]:
        return {"ok": False, "reason": "audit_failed_or_empty", "audit": audit}
    targets = [entry["path"] for entry in audit["checked"]]
    slot = "repair_candidate_backup" if state.in_repair else "incumbent_backup"
    result = await _execute(session, state, _snapshot, targets, slot=slot)
    if result["ok"]:
        if state.in_repair:
            state.has_repair_candidate = True
            state.repair_candidate_paths = targets
            state.repair_candidate_digests = dict(result.get("digests") or {})
        else:
            state.has_snapshot = True
            state.snapshot_paths = targets
            state.snapshot_digests = dict(result.get("digests") or {})
            # Bind ledger + digests immediately to this snapshot with summary_verified=False
            # until solve() confirms a produced final summary matches these exact digests.
            capture_state_bundle(state, "", summary_verified=False)
    return result


async def promote_repair_snapshot(session: Any, state: GuardState) -> dict[str, Any]:
    """Promotes a worker snapshot taken during repair once post-repair checks pass."""
    if not state.has_repair_candidate:
        return {"ok": False, "reason": "no_repair_candidate"}
    result = await _execute(
        session, state, _promote_slot, state.repair_candidate_paths, slot="repair_candidate_backup"
    )
    if result.get("ok"):
        state.has_snapshot = True
        state.snapshot_paths = list(state.repair_candidate_paths)
        state.snapshot_digests = dict(state.repair_candidate_digests)
        state.has_repair_candidate = False
        state.repair_candidate_paths = []
        state.repair_candidate_digests = {}
    return result


async def restore_incumbent(session: Any, state: GuardState) -> dict[str, Any]:
    if not state.has_snapshot:
        return {"ok": False, "reason": "no_snapshot"}
    result = await _execute(
        session, state, _restore, state.snapshot_paths, slot="incumbent_backup"
    )
    if "restored" not in result:
        return {"ok": False, "restored": [], "issues": [result["reason"]]}
    return result


async def rebuild_unverified_summary_from_disk(
    session: Any,
    state: GuardState,
    failure_issues: list[str] | None = None,
) -> str:
    """Rebuilds a summary directly from restored files when snapshot-answer pairing is unverified."""
    targets = list(state.snapshot_paths or state.deliverables)
    extracted = (
        await _execute(session, state, _extract_restored_facts, targets)
        if (targets and hasattr(session, "exec"))
        else {"ok": False, "files": []}
    )
    lines = [
        "### Unverified Snapshot Recovery Summary",
        (
            "Warning: post-repair verification failed and no verified summary was"
            " paired with the restored snapshot. Reported values below were"
            " rebuilt directly from the restored deliverable files on disk:"
        ),
    ]
    for entry in extracted.get("files") or []:
        p = str(entry.get("path", ""))
        base = posixpath.basename(p.replace("\\", "/")) or p
        lines.append(f"- `{base}`: {entry.get('summary', '')}")
    if state.quantities or state.decisions:
        claims = await reconcile_claims(session, state, "", max_issues=5)
        table = render_verified_quantities_table(claims)
        if table:
            lines.extend(["", table])
    if failure_issues:
        lines.append(
            f"- Rollback trigger: {'; '.join(str(x) for x in failure_issues[:3])}"
        )
    return "\n".join(lines).strip()


async def extract_readable_facts_summary(
    session: Any,
    state: GuardState,
    paths: list[str],
) -> str:
    """Extracts a factual summary from readable on-disk files after partial/failed rollback."""
    if not paths or not hasattr(session, "exec"):
        return ""
    extracted = await _execute(session, state, _extract_restored_facts, paths)
    file_entries = [e for e in (extracted.get("files") or []) if e.get("ok")]
    if not file_entries:
        return ""
    lines = ["Current readable deliverable values on disk:"]
    for entry in file_entries:
        p = str(entry.get("path", ""))
        base = posixpath.basename(p.replace("\\", "/")) or p
        lines.append(f"- `{base}`: {entry.get('summary', '')}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Cross-file quantity & decision claim reconciliation
# ---------------------------------------------------------------------------

_UNIT_ALIASES: dict[str, str] = {
    "$": "usd",
    "usd": "usd",
    "dollar": "usd",
    "dollars": "usd",
    "kwh": "kwh",
    "kw-h": "kwh",
    "kw·h": "kwh",
    "mwh": "mwh",
    "btuh": "btuh",
    "btu/h": "btuh",
    "btu/hr": "btuh",
    "mbtuh": "mbtuh",
    "mbh": "mbtuh",
    "ton": "tons",
    "tons": "tons",
    "tr": "tons",
    "kw": "kw",
    "mw": "mw",
    "w": "w",
    "hp": "hp",
    "°f": "degf",
    "degf": "degf",
    "f": "degf",
    "°c": "degc",
    "degc": "degc",
    "c": "degc",
    "k": "k",
    "kgal": "kgal",
    "gal": "gal",
    "gal/day": "gpd",
    "gpd": "gpd",
    "mgd": "mgd",
    "gpm": "gpm",
    "cfs": "cfs",
    "ft3/s": "cfs",
    "cfm": "cfm",
    "l/s": "l/s",
    "l/min": "l/min",
    "lpm": "l/min",
    "m3/s": "m3/s",
    "m3/h": "m3/h",
    "cmh": "m3/h",
    "m/s": "m/s",
    "ft/s": "ft/s",
    "fps": "ft/s",
    "kn-m": "knm",
    "knm": "knm",
    "kn·m": "knm",
    "n-m": "nm",
    "nm": "nm",
    "n·m": "nm",
    "kip-ft": "kip-ft",
    "ft-kip": "kip-ft",
    "ft-kips": "kip-ft",
    "kip·ft": "kip-ft",
    "kip-in": "kip-in",
    "in-kip": "kip-in",
    "in-kips": "kip-in",
    "lb-ft": "lb-ft",
    "ft-lb": "lb-ft",
    "kn": "kn",
    "n": "n",
    "mn": "mn",
    "kn/m": "kn/m",
    "n/m": "n/m",
    "n/mm": "n/mm",
    "plf": "plf",
    "lb/ft": "plf",
    "lbs/ft": "plf",
    "klf": "klf",
    "kip/ft": "klf",
    "kips/ft": "klf",
    "kip": "kips",
    "kips": "kips",
    "lbf": "lbf",
    "kg": "kg",
    "g": "g",
    "lb": "lb",
    "lbs": "lb",
    "pcf": "pcf",
    "lb/ft3": "pcf",
    "kn/m3": "kn/m3",
    "kg/m3": "kg/m3",
    "mpa": "mpa",
    "gpa": "gpa",
    "pa": "pa",
    "kpa": "kpa",
    "kn/m2": "kn/m2",
    "psf": "psf",
    "lb/ft2": "psf",
    "ksf": "ksf",
    "kip/ft2": "ksf",
    "psi": "psi",
    "psia": "psia",
    "psig": "psig",
    "ksi": "ksi",
    "bar": "bar",
    "barg": "barg",
    "inwg": "inwg",
    "mm": "mm",
    "cm": "cm",
    "km": "km",
    "m": "m",
    "ft": "ft",
    "in": "in",
    "mm2": "mm2",
    "cm2": "cm2",
    "m2": "m2",
    "ft2": "ft2",
    "sqft": "ft2",
    "sq-ft": "ft2",
    "in2": "in2",
    "sq-in": "in2",
    "acre": "acre",
    "acres": "acre",
    "ha": "ha",
    "kcmil": "kcmil",
    "mcm": "kcmil",
    "mm3": "mm3",
    "cm3": "cm3",
    "m3": "m3",
    "ft3": "ft3",
    "in3": "in3",
    "yd3": "yd3",
    "cy": "yd3",
    "ac-ft": "ac-ft",
    "mm4": "mm4",
    "cm4": "cm4",
    "m4": "m4",
    "in4": "in4",
    "%": "%",
    "pct": "%",
    "percent": "%",
    "v": "v",
    "kv": "kv",
    "a": "a",
    "ka": "ka",
    "ma": "ma",
    "va": "va",
    "kva": "kva",
    "mva": "mva",
    "var": "var",
    "kvar": "kvar",
    "mvar": "mvar",
    "ohm": "ohm",
    "ohms": "ohm",
    "kohm": "kohm",
    "mohm": "mohm",
    "hz": "hz",
    "rpm": "rpm",
}

_UNIT_DIMENSIONS: dict[str, str] = {
    "usd": "currency",
    "kwh": "energy",
    "mwh": "energy",
    "btuh": "power",
    "mbtuh": "power",
    "tons": "power",
    "kw": "power",
    "mw": "power",
    "w": "power",
    "hp": "power",
    "degf": "temp",
    "degc": "temp",
    "k": "temp",
    "kgal": "volume",
    "gal": "volume",
    "mm3": "volume",
    "cm3": "volume",
    "m3": "volume",
    "ft3": "volume",
    "in3": "volume",
    "yd3": "volume",
    "ac-ft": "volume",
    "gpd": "flow",
    "mgd": "flow",
    "gpm": "flow",
    "cfs": "flow",
    "cfm": "flow",
    "l/s": "flow",
    "l/min": "flow",
    "m3/s": "flow",
    "m3/h": "flow",
    "m/s": "velocity",
    "ft/s": "velocity",
    "knm": "moment",
    "nm": "moment",
    "kip-ft": "moment",
    "kip-in": "moment",
    "lb-ft": "moment",
    "kn/m": "line_load",
    "n/m": "line_load",
    "n/mm": "line_load",
    "plf": "line_load",
    "klf": "line_load",
    "kn": "force",
    "n": "force",
    "mn": "force",
    "kips": "force",
    "lbf": "force",
    "kg": "mass",
    "g": "mass",
    "lb": "mass",
    "pcf": "density",
    "kn/m3": "density",
    "kg/m3": "density",
    "mpa": "pressure",
    "gpa": "pressure",
    "pa": "pressure",
    "kpa": "pressure",
    "kn/m2": "pressure",
    "psf": "pressure",
    "ksf": "pressure",
    "psi": "pressure",
    "psia": "pressure",
    "psig": "pressure",
    "ksi": "pressure",
    "bar": "pressure",
    "barg": "pressure",
    "inwg": "pressure",
    "mm": "length",
    "cm": "length",
    "km": "length",
    "m": "length",
    "ft": "length",
    "in": "length",
    "mm2": "area",
    "cm2": "area",
    "m2": "area",
    "ft2": "area",
    "in2": "area",
    "acre": "area",
    "ha": "area",
    "kcmil": "area",
    "mm4": "inertia",
    "cm4": "inertia",
    "m4": "inertia",
    "in4": "inertia",
    "%": "ratio",
    "v": "voltage",
    "kv": "voltage",
    "a": "current",
    "ka": "current",
    "ma": "current",
    "va": "apparent_power",
    "kva": "apparent_power",
    "mva": "apparent_power",
    "var": "reactive_power",
    "kvar": "reactive_power",
    "mvar": "reactive_power",
    "ohm": "resistance",
    "kohm": "resistance",
    "mohm": "resistance",
    "hz": "freq",
    "rpm": "speed",
}

_SUFFIX_UNITS: dict[str, str] = {
    "usd": "usd",
    "kwh": "kwh",
    "mwh": "mwh",
    "btuh": "btuh",
    "tons": "tons",
    "ton": "tons",
    "kw": "kw",
    "mw": "mw",
    "f": "degf",
    "degf": "degf",
    "c": "degc",
    "degc": "degc",
    "kgal": "kgal",
    "gal": "gal",
    "gpm": "gpm",
    "gpd": "gpd",
    "mgd": "mgd",
    "cfs": "cfs",
    "cfm": "cfm",
    "pct": "%",
    "mpa": "mpa",
    "gpa": "gpa",
    "kpa": "kpa",
    "psi": "psi",
    "ksi": "ksi",
    "psf": "psf",
    "ksf": "ksf",
    "plf": "plf",
    "klf": "klf",
    "pcf": "pcf",
    "knm": "knm",
    "kn": "kn",
    "kips": "kips",
    "kip": "kips",
    "mm": "mm",
    "cm": "cm",
    "km": "km",
    "m": "m",
    "ft": "ft",
    "mm2": "mm2",
    "cm2": "cm2",
    "m2": "m2",
    "ft2": "ft2",
    "in2": "in2",
    "in3": "in3",
    "in4": "in4",
    "mm4": "mm4",
    "cm4": "cm4",
    "kva": "kva",
    "mva": "mva",
    "kvar": "kvar",
    "mvar": "mvar",
    "kv": "kv",
    "ka": "ka",
    "hz": "hz",
}

_DOC_REF_MASK_RE = re.compile(
    r"\b\d+\s+CFR\s+\d+(?:\.\d+)*(?:\([A-Za-z0-9]+\))*"
    r"|\b(?:NEC|UFC|NFPA|ASHRAE|ASCE|ACI|AISC|ASTM|IEEE|ISO|NISTIR|PBS-P\d+)"
    r"[-.\s#]*[A-Za-z0-9]+(?:[-.][A-Za-z0-9]+)*(?:\([A-Za-z0-9]+\))*"
    r"|\b(?:RFI|ASI|DC|VD|EC)-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b"
    r"|\b(?:Sheet|Drawing|Clause|Rev\.?|Revision)\s+[A-Z0-9]+(?:-[A-Z0-9]+)*\b"
    r"|\b[A-Z]{1,3}-\d{2,4}(?:\s+Rev\s*[A-Z0-9]+)?\b"
    r"|\b(?:19|20)\d{2}[–-](?:19|20)\d{2}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b(?:in|from|year|years|dated|established|edition)\s+(?:19|20)\d{2}\b"
    r"(?!\s*(?:°[FCfc]|%|[A-Za-z]{1,8}\b))",
    re.IGNORECASE,
)

_LIMIT_CLAUSE_MASK_RE = re.compile(
    r"\((?:limit|allowable|max|maximum|min|minimum|cutoff|reference|threshold)\b[^)]*\)"
    r"|(?:<=|>=|<|>|≤|≥|\blimit(?:\s+of)?|\ballowable(?:\s+of)?|"
    r"\bagainst(?:\s+the)?|\bvs\.?|\bbelow(?:\s+the)?|\bunder(?:\s+the)?|"
    r"\bwithin(?:\s+the)?|\bcutoff(?:\s+of)?)\s*"
    r"\$?[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?(?:\s*(?:°[FCfc]|[A-Za-z%][A-Za-z0-9/·-]{0,10}))?",
    re.IGNORECASE,
)

_NUMBER_TOKEN_RE = re.compile(
    r"(?P<curr>\$\s*)?(?P<num>[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?P<exp>[eE][-+]?\d+)?)(?![A-Za-z0-9_])"
    r"(?:\s*(?P<unit>°[FCfc]|%(?!\w)|[A-Za-z][A-Za-z0-9/·-]{0,11}))?"
)


def _norm_unit(unit: str, fallback_raw: bool = False) -> str:
    if not unit:
        return ""
    cleaned = unit.strip().lower().rstrip(".,;:")
    mapped = _UNIT_ALIASES.get(cleaned, "")
    if mapped:
        return mapped
    return cleaned if fallback_raw else ""


def _norm_ident(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _tokenize_label(text: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text or "")
    tokens = [t for t in re.findall(r"[a-z0-9]+", spaced.lower()) if len(t) > 1 or t.isdigit()]
    return [t for t in tokens if t not in _SUFFIX_UNITS]


def _infer_header_unit(header: str) -> str:
    for part in re.findall(r"°[FCfc]|%|\$|[A-Za-z][A-Za-z0-9/·-]*", header or ""):
        u = _norm_unit(part)
        if u:
            return u
    parts = (header or "").strip("` ").split("_")
    if len(parts) >= 2:
        return _SUFFIX_UNITS.get(parts[-1].lower(), "")
    return ""


def _strip_unit_suffix_norm(text: str) -> str:
    tokens = _tokenize_label(text)
    return "".join(tokens)


def _label_match_score(header_part: str, q: dict[str, Any]) -> int:
    """Scores label match strength: 3 = exact, 2 = qualified token superset, 0 = none."""
    h_clean = header_part.strip("` *")
    # Remove parenthetical unit annotations like "(kW)" when comparing field base names.
    h_no_paren = re.sub(r"\([^)]*\)", " ", h_clean)
    h_norm = _norm_ident(h_clean)
    if not h_norm:
        return 0
    h_base = _strip_unit_suffix_norm(h_no_paren)
    h_tokens = _tokenize_label(h_no_paren)
    h_token_set = set(h_tokens)
    qualifiers = {"total", "net", "gross", "peak", "min", "max", "aux", "basic", "baseline", "spare"}

    best = 0
    for candidate in (q.get("field", ""), q.get("label", ""), q.get("id", "")):
        if not candidate:
            continue
        c_norm = _norm_ident(candidate)
        c_base = _strip_unit_suffix_norm(candidate)
        c_tokens = _tokenize_label(candidate)
        if c_norm and (h_norm == c_norm or (c_base and h_base == c_base)):
            return 3
        if c_tokens and all(ct in h_token_set for ct in c_tokens):
            extra = h_token_set - set(c_tokens)
            # Prevent an unqualified field like "Cost" or "Load" from binding to "Capital Cost" or "Aux Load"
            if len(c_tokens) >= 2 and not (extra & qualifiers):
                best = max(best, 2)
    return best


def _label_matches(header_part: str, q: dict[str, Any]) -> bool:
    return _label_match_score(header_part, q) > 0


def _extract_numbers(text: str, mask_limits: bool = True) -> list[dict[str, Any]]:
    cleaned = _DOC_REF_MASK_RE.sub(" ", text)
    if mask_limits:
        cleaned = _LIMIT_CLAUSE_MASK_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("`", " ")
    out = []
    for m in _NUMBER_TOKEN_RE.finditer(cleaned):
        raw_num = m.group("num")
        curr = (m.group("curr") or "").strip()
        raw_unit = (m.group("unit") or "").strip()
        # Avoid capturing words like "is", "in", "to", "or", "at", "vs" as units.
        norm_u = "usd" if curr == "$" else _norm_unit(raw_unit)
        unit_display = "$" if curr == "$" else (raw_unit if norm_u else "")
        # Also detect an unknown explicit unit word only if it looks like a real unit
        # right after a number (e.g. "kVA", "barg", "psig") and isn't a common stopword.
        stopwords = {
            "and",
            "or",
            "vs",
            "to",
            "in",
            "at",
            "of",
            "on",
            "by",
            "for",
            "per",
            "is",
            "are",
            "was",
            "with",
            "from",
            "against",
            "pass",
            "fail",
            "ok",
            "cells",
            "cell",
            "items",
            "rows",
            "hours",
            "years",
            "year",
        }
        explicit_unknown_unit = ""
        if not norm_u and raw_unit and raw_unit.lower().rstrip(".,;:") not in stopwords:
            trimmed_u = raw_unit.rstrip(".,;:")
            if len(trimmed_u) <= 8 and any(ch.isalpha() for ch in trimmed_u):
                explicit_unknown_unit = trimmed_u
        digits = raw_num.replace(",", "")
        exp_str = m.group("exp") or ""
        mantissa = digits[: len(digits) - len(exp_str)] if exp_str else digits
        mant_dec = len(mantissa.split(".", 1)[1]) if "." in mantissa else 0
        exp_int = int(exp_str[1:]) if exp_str else 0
        decimals = mant_dec - exp_int
        try:
            val = float(digits)
        except ValueError:
            continue
        out.append(
            {
                "value": val,
                "raw": raw_num,
                "decimals": decimals,
                "unit": norm_u,
                "raw_unit": unit_display or explicit_unknown_unit,
                "unknown_unit": explicit_unknown_unit,
            }
        )
    return out


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip().removeprefix("|").removesuffix("|")
    return [cell.strip() for cell in stripped.split("|")]


def _is_md_separator(cells: list[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c != "")


def _parse_md_tables(text: str) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in text.splitlines():
        if "|" in line and line.strip().startswith("|"):
            cells = _split_md_row(line)
            if not _is_md_separator(cells):
                current.append(cells)
        else:
            if len(current) >= 2:
                tables.append(current)
            current = []
    if len(current) >= 2:
        tables.append(current)
    return tables


def _select_candidate_from_segment(
    header_part: str,
    cell_segment: str,
    q: dict[str, Any],
) -> tuple[str, dict[str, Any] | None, str]:
    """Selects a numeric candidate from a matched cell/line segment with unit checks."""
    mask_limits = q.get("role") != "governing_limit"
    nums = _extract_numbers(cell_segment, mask_limits=mask_limits)
    if not nums:
        return "not_found", None, ""
    expected_unit = _norm_unit(q.get("unit", ""), fallback_raw=True)
    header_unit = _infer_header_unit(header_part)
    if not expected_unit:
        return "found", nums[0], ""

    # 1. Exact inline unit match (handles multi-unit cells like "820 tons (11,395,759 BTUH)").
    exact_inline = [
        n
        for n in nums
        if n["unit"] == expected_unit
        or (n["unknown_unit"] and n["unknown_unit"].lower() == expected_unit)
    ]
    if exact_inline:
        return "found", exact_inline[0], ""

    # 2. Unlabeled number inheriting unit from table header.
    unlabeled = [n for n in nums if not n["unit"] and not n["unknown_unit"]]
    if unlabeled and (header_unit == expected_unit or not header_unit):
        return "found", unlabeled[0], ""

    # 3. Classify unit discrepancy: same physical dimension (e.g. MW vs kW) -> unsupported conversion warning;
    #    different dimension or unaliased wrong unit (e.g. lb vs kg) -> hard unit error.
    seen_norm = [
        n["unit"] or _norm_unit(n["unknown_unit"], fallback_raw=True)
        for n in nums
        if (n["unit"] or n["unknown_unit"])
    ]
    if header_unit and header_unit != expected_unit:
        seen_norm.append(header_unit)
    seen_raw = [n["raw_unit"] or n["unit"] for n in nums if (n["raw_unit"] or n["unit"])]
    if header_unit and header_unit != expected_unit:
        seen_raw.append(header_unit)
    exp_dim = _UNIT_DIMENSIONS.get(expected_unit, "")
    same_dim_convertible = bool(
        exp_dim
        and seen_norm
        and all(_UNIT_DIMENSIONS.get(u, "") == exp_dim for u in seen_norm)
        and {expected_unit, *seen_norm} <= {"kw", "mw", "w", "kwh", "mwh", "gal", "kgal", "pa", "kpa", "mpa", "gpa", "mm", "cm", "m", "v", "kv"}
    )
    kind = "unit_conversion_unsupported" if same_dim_convertible else "unit_incompatible"
    return (
        kind,
        None,
        f"expected unit {q.get('unit')!r}, found {', '.join(dict.fromkeys(seen_raw)) or 'unrecognized unit'}",
    )


def _match_all_quantities_in_text(
    text: str,
    q: dict[str, Any],
    all_entities: set[str],
    all_bases: set[str],
) -> tuple[str, list[dict[str, Any]], str]:
    """Finds all matched occurrences of `q` across tables and prose in `text`."""
    entity = (q.get("entity") or "").strip()
    basis = (q.get("basis") or "").strip()
    other_entities = {e.lower() for e in all_entities if e.lower() != entity.lower()}
    other_bases = {b.lower() for b in all_bases if b and b.lower() != basis.lower()}

    found_candidates: list[dict[str, Any]] = []
    unit_conv_note = ""
    unit_incompat_note = ""

    def record_outcome(st: str, cand: dict[str, Any] | None, note: str) -> None:
        nonlocal unit_conv_note, unit_incompat_note
        if st == "found" and cand is not None:
            found_candidates.append(cand)
        elif st == "unit_incompatible":
            unit_incompat_note = note
        elif st == "unit_conversion_unsupported":
            unit_conv_note = note

    # Pass 1: Markdown tables (ranked by label match score so exact matches beat partial tokens).
    for table in _parse_md_tables(text):
        headers = table[0]
        table_hits: list[tuple[int, str, str]] = []
        if entity:
            ent_col = None
            for cidx, h in enumerate(headers):
                if _norm_ident(h) == _norm_ident(entity) or re.search(
                    rf"\b{re.escape(entity)}\b", h, re.IGNORECASE
                ):
                    ent_col = cidx
                    break
            if ent_col is not None:
                for row in table[1:]:
                    if ent_col >= len(row) or not row:
                        continue
                    row_hdr = row[0]
                    cell_txt = row[ent_col]
                    h_parts = [p.strip() for p in row_hdr.split("/")]
                    c_parts = [p.strip() for p in cell_txt.split("/")]
                    for pidx, h_part in enumerate(h_parts):
                        if re.fullmatch(
                            r"(?:limit|allowable|max|min|threshold|cutoff)\b.*",
                            h_part.strip("` *"),
                            re.IGNORECASE,
                        ) and q.get("role") != "governing_limit":
                            continue
                        sc = _label_match_score(h_part, q)
                        if sc > 0:
                            seg = (
                                c_parts[pidx]
                                if len(c_parts) == len(h_parts)
                                else (
                                    c_parts[0]
                                    if pidx == 0
                                    and len(h_parts) >= 2
                                    and "limit" in h_parts[-1].lower()
                                    and len(c_parts) >= 2
                                    else cell_txt
                                )
                            )
                            table_hits.append((sc, h_part, seg))

            for row in table[1:]:
                if not row:
                    continue
                if not (
                    _norm_ident(row[0]) == _norm_ident(entity)
                    or re.search(rf"\b{re.escape(entity)}\b", row[0], re.IGNORECASE)
                ):
                    continue
                for cidx in range(1, min(len(headers), len(row))):
                    col_hdr = headers[cidx]
                    cell_txt = row[cidx]
                    h_parts = [p.strip() for p in col_hdr.split("/")]
                    c_parts = [p.strip() for p in cell_txt.split("/")]
                    for pidx, h_part in enumerate(h_parts):
                        sc = _label_match_score(h_part, q)
                        if sc > 0:
                            seg = (
                                c_parts[pidx]
                                if len(c_parts) == len(h_parts)
                                else cell_txt
                            )
                            table_hits.append((sc, h_part, seg))
        else:
            for row in table:
                if len(row) >= 2:
                    sc = _label_match_score(row[0], q)
                    if sc > 0:
                        table_hits.append((sc, row[0], row[1]))

        if table_hits:
            best_sc = max(sc for sc, _, _ in table_hits)
            for sc, h_part, seg in table_hits:
                if sc == best_sc:
                    st, cand, note = _select_candidate_from_segment(h_part, seg, q)
                    record_outcome(st, cand, note)

    # Pass 2: Explicit KEY = VALUE / KEY: VALUE assignments and labeled prose lines across full document.
    active_heading_entity = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("|"):
            continue
        if line.startswith("#"):
            active_heading_entity = ""
            for ent in all_entities:
                if ent and re.search(rf"\b{re.escape(ent)}\b", line, re.IGNORECASE):
                    active_heading_entity = ent
                    break
            continue

        line_lower = line.lower()
        if (
            basis
            and any(re.search(rf"\b{re.escape(ob)}\b", line_lower) for ob in other_bases)
            and not re.search(rf"\b{re.escape(basis.lower())}\b", line_lower)
        ):
            continue

        work_line = line
        if entity:
            has_own_ent = bool(
                re.search(rf"\b{re.escape(entity)}\b", work_line, re.IGNORECASE)
            )
            has_other_ent = any(
                re.search(rf"\b{re.escape(oe)}\b", line_lower) for oe in other_entities
            )
            if not has_own_ent:
                if has_other_ent or active_heading_entity.lower() != entity.lower():
                    continue
            elif has_other_ent:
                # Split on semicolons, conjunctions, or sibling entity boundaries.
                clauses = re.split(
                    r"[;]|,\s*(?:(?:and|while|whereas|but)\s+)?|\s+(?:and|while|whereas|but)\s+",
                    work_line,
                )
                scoped = [
                    c
                    for c in clauses
                    if re.search(rf"\b{re.escape(entity)}\b", c, re.IGNORECASE)
                    and not any(
                        re.search(rf"\b{re.escape(oe)}\b", c.lower())
                        for oe in other_entities
                    )
                ]
                if scoped:
                    work_line = " ; ".join(scoped)
                else:
                    continue

        matched_assign = False
        for name_cand in (q.get("field", ""), q.get("label", ""), q.get("id", "")):
            if not name_cand:
                continue
            for assign_m in re.finditer(
                rf"(?i)(?:`|\b){re.escape(name_cand)}`?\s*[:=]\s*([^;,|\n]+)",
                work_line,
            ):
                matched_assign = True
                st, cand, note = _select_candidate_from_segment(
                    name_cand, assign_m.group(1), q
                )
                record_outcome(st, cand, note)
            if matched_assign:
                break
        if matched_assign:
            continue

        lhs = line.split(":", 1)[0] if ":" in line else work_line
        if _label_match_score(lhs, q) > 0:
            rhs = work_line
            if ":" in line and entity and has_other_ent if entity else ":" in work_line:
                rhs = work_line.split(":", 1)[-1] if ":" in work_line else work_line
            for name_cand in (q.get("field", ""), q.get("label", ""), q.get("id", ""), entity):
                if name_cand:
                    rhs = re.sub(re.escape(name_cand), " ", rhs, flags=re.IGNORECASE)
            st, cand, note = _select_candidate_from_segment(
                q.get("field") or q.get("label") or "", rhs, q
            )
            record_outcome(st, cand, note)

    if found_candidates:
        return "found", found_candidates, ""
    if unit_incompat_note:
        return "unit_incompatible", [], unit_incompat_note
    if unit_conv_note:
        return "unit_conversion_unsupported", [], unit_conv_note
    return "not_found", [], ""


def _decimals_from_raw(raw_str: str, default: int = 6) -> int:
    s = (raw_str or "").strip().replace(",", "").lstrip("$").strip()
    if not s:
        return default
    m = re.fullmatch(r"[-+]?(\d+(?:\.\d+)?)([eE][-+]?\d+)?", s)
    if not m:
        return default
    mant, exp_s = m.group(1), m.group(2) or ""
    mant_d = len(mant.split(".", 1)[1]) if "." in mant else 0
    exp_i = int(exp_s[1:]) if exp_s else 0
    return mant_d - exp_i


def _numbers_match(
    source_val: float,
    reported_val: float,
    displayed_decimals: int,
    explicit_precision: int | None = None,
) -> tuple[bool, float]:
    if explicit_precision is not None:
        # Require at least explicit_precision unless source_val is exact at displayed_decimals.
        if displayed_decimals < explicit_precision and abs(
            source_val - round(source_val, displayed_decimals)
        ) > 1e-9:
            tol_req = 0.5 * (10.0 ** (-explicit_precision)) + 1e-9
            return False, tol_req
        eff_decimals = max(displayed_decimals, explicit_precision)
    else:
        eff_decimals = displayed_decimals
    tol = 0.5 * (10.0 ** (-eff_decimals)) + 1e-9
    rounded_src = round(source_val, eff_decimals)
    diff = abs(reported_val - source_val)
    ok = diff <= tol or abs(reported_val - rounded_src) <= 1e-9
    return ok, tol


def _parse_destination_spec(
    state: GuardState, dest: str
) -> dict[str, str]:
    """Parses destination strings like 'final_message', 'report.md', 'submission.zip:design_basis.md', or 'out.json#$.val'."""
    raw = dest.strip()
    if raw == "final_message":
        return {"kind": "final_message", "key": "final_message", "path": "", "zip_member": "", "locator": ""}
    locator = ""
    if "#" in raw:
        raw, locator = raw.split("#", 1)
    zip_member = ""
    # Split archive:member while preserving Windows drive letters like C:\...
    m_zip = re.match(r"^(.+?\.zip):(.+)$", raw, re.IGNORECASE)
    if m_zip:
        path_part, zip_member = m_zip.group(1), m_zip.group(2)
    else:
        path_part = raw
    resolved = _resolve_one_path(state, path_part)
    key = f"{resolved}:{zip_member}#{locator}" if (zip_member or locator) else resolved
    return {
        "kind": "file",
        "key": key,
        "path": resolved,
        "zip_member": zip_member,
        "locator": locator,
    }


def _phrase_present(text_lower: str, phrase: str) -> bool:
    p = (phrase or "").strip().lower()
    if not p:
        return True
    nums = _extract_numbers(phrase, mask_limits=False)
    words = [
        w
        for w in re.findall(r"[a-z]{3,}", p)
        if w not in ("deg", "degf", "degc", "the", "and", "for")
    ]
    if nums:
        if not all(re.search(rf"\b{re.escape(w)}\b", text_lower) for w in words):
            return False
        text_nums = _extract_numbers(text_lower, mask_limits=False)
        for pn in nums:
            p_unit = pn["unit"] or _norm_unit(pn["unknown_unit"], fallback_raw=True)
            tol = 0.5 * (10.0 ** (-pn["decimals"])) + 1e-6
            matched_num = False
            for tn in text_nums:
                t_unit = tn["unit"] or _norm_unit(tn["unknown_unit"], fallback_raw=True)
                if p_unit and t_unit != p_unit:
                    continue
                if abs(tn["value"] - pn["value"]) <= tol:
                    matched_num = True
                    break
            if not matched_num:
                return False
        return True
    if p in text_lower:
        return True
    if words and len(words) >= 2:
        return all(re.search(rf"\b{re.escape(w)}\b", text_lower) for w in words)
    return False


def _action_present(text_lower: str, action: str) -> bool:
    """Checks decision action presence with negation-polarity awareness."""
    a = (action or "").strip().lower()
    if not a:
        return True
    neg_tokens = {"not", "no", "never", "neither", "non", "without"}
    a_words = re.findall(r"[a-z0-9]+", a)
    action_is_negated = bool(set(a_words) & neg_tokens)
    if action_is_negated:
        # Require contiguous or local negated phrase (within 4 words), not document-wide bag-of-words.
        core = [w for w in a_words if w not in neg_tokens and len(w) >= 3]
        if a in text_lower:
            return True
        if not core:
            return any(re.search(rf"\b{re.escape(n)}\b", text_lower) for n in neg_tokens)
        neg_pat = "|".join(re.escape(n) for n in neg_tokens)
        return all(
            re.search(rf"\b(?:{neg_pat})\b(?:\W+\w+){{0,3}}\W+\b{re.escape(cw)}\b", text_lower)
            for cw in core
        )
    # Affirmative action (e.g. "required", "approve"): must appear WITHOUT preceding negation!
    for m in re.finditer(re.escape(a), text_lower):
        prefix = text_lower[max(0, m.start() - 25) : m.start()]
        if not re.search(r"\b(?:not|no|never|neither|cannot|isn't|aren't)\s+$", prefix):
            return True
    return False


def _scope_decision_window(
    text: str, entity: str, all_entities: set[str]
) -> str:
    """Scopes decision checking to lines/sections compatible with `entity`."""
    if not entity:
        return text
    other_ents = {e.lower() for e in all_entities if e.lower() != entity.lower()}
    kept: list[str] = []
    active_heading_other = False
    for raw_line in text.splitlines():
        ll = raw_line.lower()
        has_own = bool(re.search(rf"\b{re.escape(entity)}\b", raw_line, re.IGNORECASE))
        has_other = any(re.search(rf"\b{re.escape(oe)}\b", ll) for oe in other_ents)
        if raw_line.strip().startswith("#"):
            active_heading_other = has_other and not has_own
        if has_own and has_other:
            clauses = re.split(
                r"[;]|,\s*(?:(?:and|while|whereas|but)\s+)?", raw_line
            )
            sub = [
                c
                for c in clauses
                if re.search(rf"\b{re.escape(entity)}\b", c, re.IGNORECASE)
                or not any(re.search(rf"\b{re.escape(oe)}\b", c.lower()) for oe in other_ents)
            ]
            if sub:
                kept.append(" ; ".join(sub))
        elif has_other and not has_own:
            continue
        elif not active_heading_other:
            kept.append(raw_line)
    return "\n".join(kept)


async def reconcile_claims(
    session: Any,
    state: GuardState,
    final_message: str = "",
    max_issues: int = 5,
) -> dict[str, Any]:
    """Verifies linked quantities and required decisions against final packaged bytes and final_message."""
    if not state.quantities and not state.decisions:
        empty = {
            "ok": True,
            "counts": {
                "expected": 0,
                "linked": 0,
                "matched": 0,
                "mismatched": 0,
                "unresolved": 0,
            },
            "issues": [],
            "all_issues": [],
            "warnings": [],
            "facts": {},
        }
        state.last_reconcile = empty
        return empty

    all_paths: list[str] = []
    source_specs: list[dict[str, str]] = []
    doc_specs_by_key: dict[str, dict[str, str]] = {}

    for qid, q in state.quantities.items():
        spath = q.get("source_path", "")
        if spath:
            resolved_src = _resolve_one_path(state, spath)
            all_paths.append(resolved_src)
            source_specs.append(
                {
                    "id": qid,
                    "path": resolved_src,
                    "zip_member": q.get("zip_member", ""),
                    "locator": q.get("locator", ""),
                }
            )
        for dest in q.get("destinations") or ["final_message"]:
            dspec = _parse_destination_spec(state, dest)
            if dspec["kind"] == "file":
                all_paths.append(dspec["path"])
                doc_specs_by_key[dspec["key"]] = dspec

    for dec in state.decisions.values():
        for dest in dec.get("destinations") or ["final_message"]:
            dspec = _parse_destination_spec(state, dest)
            if dspec["kind"] == "file":
                all_paths.append(dspec["path"])
                doc_specs_by_key[dspec["key"]] = dspec

    unique_paths = list(dict.fromkeys(all_paths))
    inspected: dict[str, Any] = {"ok": True, "digests": {}, "sources": {}, "docs": {}}
    if unique_paths:
        inspected = await _execute(
            session,
            state,
            _inspect_claims,
            unique_paths,
            claims_spec={
                "sources": source_specs,
                "docs": list(doc_specs_by_key.values()),
            },
        )
        if not inspected.get("ok"):
            fail_res = {
                "ok": False,
                "counts": {
                    "expected": len(state.quantities) + len(state.decisions),
                    "linked": len(source_specs),
                    "matched": 0,
                    "mismatched": 0,
                    "unresolved": len(state.quantities) + len(state.decisions),
                },
                "issues": [f"Claim inspection failed: {inspected.get('reason', 'unknown')}"],
                "all_issues": [f"Claim inspection failed: {inspected.get('reason', 'unknown')}"],
                "warnings": [],
                "facts": {},
            }
            state.last_reconcile = fail_res
            return fail_res

    # Invalidate stale cached facts whenever a file's SHA-256 digest changes.
    new_digests: dict[str, str] = inspected.get("digests") or {}
    for dkey in list(state.fact_cache):
        if state.fact_cache[dkey].get("digest") != new_digests.get(dkey):
            del state.fact_cache[dkey]

    sources_out = inspected.get("sources") or {}
    docs_out = inspected.get("docs") or {}

    all_entities = {
        e
        for item in (*state.quantities.values(), *state.decisions.values())
        if (e := item.get("entity", "").strip())
    }
    all_bases = {
        q.get("basis", "").strip()
        for q in state.quantities.values()
        if q.get("basis", "").strip()
    }

    expected = 0
    linked = 0
    matched = 0
    mismatched = 0
    unresolved = 0
    prioritized_issues: list[tuple[int, str]] = []
    warnings: list[str] = []
    verified_facts: dict[str, dict[str, Any]] = {}
    final_message_rewrites: list[dict[str, Any]] = []

    def _format_verified_number(
        val: float,
        src_raw: str,
        precision: int | None,
        ref_raw: str = "",
        ref_decimals: int = 0,
    ) -> str:
        use_comma = "," in ref_raw and abs(val) >= 1000
        if isinstance(precision, int) and precision >= 0:
            return f"{val:,.{precision}f}" if use_comma else f"{val:.{precision}f}"
        src_dec = _decimals_from_raw(src_raw, default=0)
        dec = max(0, ref_decimals, src_dec)
        if dec <= 6 and math.isfinite(val):
            return f"{val:,.{dec}f}" if use_comma else f"{val:.{dec}f}"
        return f"{val:,.6g}" if use_comma else f"{val:.6g}"

    role_rank = {"governing_limit": 1, "objective": 1, "summary": 2}

    # 1. Reconcile linked quantities.
    for qid, q in state.quantities.items():
        destinations = q.get("destinations") or ["final_message"]
        is_req = bool(q.get("required", True))
        spath = q.get("source_path", "")
        zmem = q.get("zip_member", "")
        dkey = f"{_resolve_one_path(state, spath)}:{zmem}" if (spath and zmem) else (_resolve_one_path(state, spath) if spath else "")

        if not spath:
            unresolved += len(destinations)
            expected += len(destinations)
            warnings.append(f"quantity '{qid}': no source_path linked")
            continue

        linked += len(destinations)
        expected += len(destinations)
        src_info = sources_out.get(qid) or {"status": "missing_source", "reason": "not inspected"}
        st = src_info.get("status")
        if st == "missing_cache":
            unresolved += len(destinations)
            warnings.append(
                f"quantity '{qid}': {src_info.get('reason', 'formula lacks cached value')}"
            )
            continue
        if st != "ok" or "number" not in src_info:
            unresolved += len(destinations)
            warnings.append(
                f"quantity '{qid}': unavailable source value ({src_info.get('reason', st)})"
            )
            continue

        src_val = float(src_info["number"])
        if dkey and dkey in new_digests:
            state.fact_cache.setdefault(
                dkey, {"digest": new_digests[dkey], "facts": {}}
            )["facts"][qid] = src_val
        verified_facts[qid] = {
            "id": qid,
            "entity": q.get("entity", ""),
            "field": q.get("field") or q.get("label") or qid,
            "value": src_val,
            "unit": q.get("unit", ""),
            "precision": q.get("precision"),
            "source": f"{spath}:{zmem}#{q.get('locator', '')}".strip(":#"),
        }

        prio = role_rank.get(q.get("role", "summary"), 2)
        ent_prefix = f"[{q['entity']}] " if q.get("entity") else ""
        label_desc = f"{ent_prefix}{q.get('field') or q.get('label') or qid}"

        for dest in destinations:
            dspec = _parse_destination_spec(state, dest)
            if dspec["kind"] == "final_message":
                dest_text = final_message or ""
                if not dest_text.strip():
                    if is_req:
                        mismatched += 1
                        prioritized_issues.append(
                            (prio, f"{label_desc} missing from final_message (empty final_message)")
                        )
                        final_message_rewrites.append(
                            {
                                "kind": "missing",
                                "id": qid,
                                "entity": q.get("entity", ""),
                                "field": q.get("field") or q.get("label") or qid,
                                "labels": [
                                    c for c in (q.get("field", ""), q.get("label", ""), qid) if c
                                ],
                                "verified_formatted": _format_verified_number(
                                    src_val, str(src_info.get("raw", "")), q.get("precision")
                                ),
                                "unit": q.get("unit", ""),
                            }
                        )
                    else:
                        unresolved += 1
                    continue
                m_status, cands, note = _match_all_quantities_in_text(
                    dest_text, q, all_entities, all_bases
                )
            else:
                doc_info = docs_out.get(dspec["key"]) or {"status": "missing_doc"}
                if doc_info.get("status") != "ok":
                    if is_req:
                        mismatched += 1
                        prioritized_issues.append(
                            (
                                prio,
                                (
                                    f"Required destination '{dest}' for {label_desc} is missing or unreadable"
                                    f" ({doc_info.get('reason', 'missing')})"
                                ),
                            )
                        )
                    else:
                        unresolved += 1
                        warnings.append(
                            f"quantity '{qid}' destination '{dest}': {doc_info.get('reason', 'missing')}"
                        )
                    continue
                if "number" in doc_info:
                    raw_dec = _decimals_from_raw(str(doc_info.get("raw", "")), default=6)
                    ok_num, _ = _numbers_match(
                        src_val,
                        float(doc_info["number"]),
                        raw_dec,
                        q.get("precision"),
                    )
                    if ok_num:
                        matched += 1
                    else:
                        mismatched += 1
                        prioritized_issues.append(
                            (
                                prio,
                                f"{label_desc} in '{dest}' is {doc_info['raw']}, but authoritative"
                                f" source is {src_val} {q.get('unit', '')}".rstrip(),
                            )
                        )
                    continue
                m_status, cands, note = _match_all_quantities_in_text(
                    doc_info.get("text", ""), q, all_entities, all_bases
                )

            if m_status == "unit_conversion_unsupported":
                unresolved += 1
                warnings.append(f"quantity '{qid}' in '{dest}': {note}")
            elif m_status == "unit_incompatible":
                if is_req:
                    mismatched += 1
                    prioritized_issues.append(
                        (prio, f"Incompatible unit for {label_desc} in '{dest}': {note}")
                    )
                else:
                    unresolved += 1
                    warnings.append(f"quantity '{qid}' in '{dest}': {note}")
            elif m_status != "found" or not cands:
                if is_req:
                    mismatched += 1
                    prioritized_issues.append(
                        (
                            prio,
                            f"Required claim {label_desc} ({src_val} {q.get('unit', '')})".rstrip()
                            + f" is missing or unlabeled in '{dest}'",
                        )
                    )
                    if dspec["kind"] == "final_message":
                        final_message_rewrites.append(
                            {
                                "kind": "missing",
                                "id": qid,
                                "entity": q.get("entity", ""),
                                "field": q.get("field") or q.get("label") or qid,
                                "labels": [
                                    c for c in (q.get("field", ""), q.get("label", ""), qid) if c
                                ],
                                "verified_formatted": _format_verified_number(
                                    src_val, str(src_info.get("raw", "")), q.get("precision")
                                ),
                                "unit": q.get("unit", ""),
                            }
                        )
                else:
                    unresolved += 1
                    warnings.append(f"quantity '{qid}' not found in '{dest}'")
            else:
                bad_cand = None
                for cand in cands:
                    ok_num, _ = _numbers_match(
                        src_val,
                        float(cand["value"]),
                        int(cand["decimals"]),
                        q.get("precision"),
                    )
                    if not ok_num:
                        bad_cand = cand
                        break
                if bad_cand is None:
                    matched += 1
                else:
                    mismatched += 1
                    unit_str = f" {q['unit']}" if q.get("unit") else ""
                    prioritized_issues.append(
                        (
                            prio,
                            (
                                f"Stale value for {label_desc} in '{dest}': reported {bad_cand['raw']}{unit_str},"
                                f" authoritative source has {src_val}{unit_str}"
                            ),
                        )
                    )
                    if dspec["kind"] == "final_message":
                        stale_vals = list(
                            dict.fromkeys(
                                c["raw"]
                                for c in cands
                                if not _numbers_match(
                                    src_val,
                                    float(c["value"]),
                                    int(c["decimals"]),
                                    q.get("precision"),
                                )[0]
                            )
                        )
                        final_message_rewrites.append(
                            {
                                "kind": "stale",
                                "id": qid,
                                "entity": q.get("entity", ""),
                                "field": q.get("field") or q.get("label") or qid,
                                "labels": [
                                    c for c in (q.get("field", ""), q.get("label", ""), qid) if c
                                ],
                                "stale_raws": stale_vals,
                                "verified_formatted": _format_verified_number(
                                    src_val,
                                    str(src_info.get("raw", "")),
                                    q.get("precision"),
                                    str(bad_cand["raw"]),
                                    int(bad_cand["decimals"]),
                                ),
                                "unit": q.get("unit", ""),
                            }
                        )

    # 2. Reconcile required decisions & disposition memos.
    for did, dec in state.decisions.items():
        destinations = dec.get("destinations") or ["final_message"]
        expected += len(destinations)
        linked += len(destinations)
        ent = (dec.get("entity") or "").strip()
        ent_prefix = f"[{ent}] " if ent else ""
        for dest in destinations:
            dspec = _parse_destination_spec(state, dest)
            if dspec["kind"] == "final_message":
                text = final_message or ""
            else:
                doc_info = docs_out.get(dspec["key"]) or {}
                if doc_info.get("status") != "ok":
                    mismatched += 1
                    prioritized_issues.append(
                        (0, f"Decision '{did}' target document '{dest}' is missing or unreadable")
                    )
                    continue
                text = doc_info.get("text", "")

            scoped_text = _scope_decision_window(text, ent, all_entities)
            text_lower = scoped_text.lower()
            missing_parts = []
            if ent and not re.search(rf"\b{re.escape(ent)}\b", text, re.IGNORECASE):
                missing_parts.append(f"entity {ent!r}")
            if dec.get("term") and not _phrase_present(text_lower, dec["term"]):
                missing_parts.append(f"ordinary-language term {dec['term']!r}")
            if dec.get("evidence") and not _phrase_present(text_lower, dec["evidence"]):
                missing_parts.append(f"evidence {dec['evidence']!r}")
            if dec.get("threshold") and not _phrase_present(text_lower, dec["threshold"]):
                missing_parts.append(f"governing threshold {dec['threshold']!r}")
            if dec.get("action") and not _action_present(text_lower, dec["action"]):
                missing_parts.append(f"written action/decision {dec['action']!r}")
            if dec.get("machine_field"):
                mf_norm = re.sub(r"\s+", "", dec["machine_field"]).lower()
                if mf_norm not in re.sub(r"\s+", "", text).lower():
                    missing_parts.append(f"machine field {dec['machine_field']!r}")
            if dec.get("has_conflict"):
                if not dec.get("governing_rule") or not _phrase_present(
                    text_lower, dec["governing_rule"]
                ):
                    missing_parts.append("governing project conflict rule")
                if dec.get("open_issue") and not _phrase_present(
                    text_lower, dec["open_issue"]
                ):
                    missing_parts.append(f"open issue {dec['open_issue']!r}")
            ev_status = dec.get("evidence_status", "verified")
            if ev_status in ("missing", "assumed"):
                if ev_status not in text_lower and not (
                    ev_status == "missing"
                    and any(w in text_lower for w in ("incomplete", "pending", "omitted", "not provided"))
                ) and not (
                    ev_status == "assumed"
                    and any(w in text_lower for w in ("assumption", "provisional", "unverified"))
                ):
                    missing_parts.append(f"explicit {ev_status}-evidence classification")
                if not dec.get("release_condition") or not _phrase_present(
                    text_lower, dec["release_condition"]
                ):
                    missing_parts.append("condition for release")

            if missing_parts:
                mismatched += 1
                prioritized_issues.append(
                    (
                        0,
                        f"Decision '{did}' {ent_prefix}in '{dest}' omits required elements: "
                        + ", ".join(missing_parts),
                    )
                )
            else:
                matched += 1

    prioritized_issues.sort(key=lambda pair: pair[0])
    all_issue_msgs = [msg for _, msg in prioritized_issues]
    capped_issues = all_issue_msgs[: max(1, max_issues)]
    result = {
        "ok": len(all_issue_msgs) == 0,
        "counts": {
            "expected": expected,
            "linked": linked,
            "matched": matched,
            "mismatched": mismatched,
            "unresolved": unresolved,
        },
        "issues": capped_issues,
        "all_issues": all_issue_msgs,
        "warnings": warnings[:25],
        "facts": verified_facts,
        "final_message_rewrites": final_message_rewrites,
    }
    state.last_reconcile = result
    return result


def render_verified_quantities_table(reconcile_result: dict[str, Any]) -> str:
    """Renders a Markdown numeric summary table directly from verified source facts."""
    facts = reconcile_result.get("facts") or {}
    if not facts:
        return ""
    lines = [
        "| Entity | Quantity | Verified Value | Unit | Authoritative Source |",
        "|---|---|---:|---|---|",
    ]
    for qid, info in sorted(
        facts.items(), key=lambda kv: (kv[1].get("entity", ""), kv[1].get("field", ""), kv[0])
    ):
        val = info["value"]
        prec = info.get("precision")
        if isinstance(prec, int) and prec >= 0:
            formatted = f"{val:,.{prec}f}"
        elif math.isfinite(val) and val == round(val):
            formatted = f"{round(val):,}"
        else:
            formatted = f"{val:,.6g}"
        lines.append(
            f"| {info.get('entity') or '-'} | {info.get('field', qid)} | {formatted} |"
            f" {info.get('unit', '')} | `{info.get('source', '')}` |"
        )
    return "\n".join(lines)


async def _upsert(session: Any, state: GuardState, args: dict[str, Any]) -> dict[str, Any]:
    constraints = copy.deepcopy(state.constraints)
    updates = args.get("constraints", [])
    if not isinstance(updates, list):
        raise TypeError("constraints must be an array")
    for update in updates:
        if (
            not isinstance(update, dict)
            or not isinstance(update.get("id"), str)
            or not update["id"].strip()
        ):
            raise ValueError("Each constraint needs a non-empty string id")
        key = update["id"].strip()
        item = {"id": key, **_DEFAULTS, **constraints.get(key, {})}
        for field_name, value in update.items():
            if field_name == "id":
                continue
            if field_name not in item or not isinstance(
                value, bool if field_name == "hard" else str
            ):
                raise ValueError(f"Invalid constraint field: {field_name}")
            item[field_name] = value
        if item["status"] not in _STATUSES:
            raise ValueError(f"Invalid constraint status for {key}")
        constraints[key] = item

    quantities = copy.deepcopy(state.quantities)
    q_updates = args.get("quantities", [])
    if not isinstance(q_updates, list):
        raise TypeError("quantities must be an array")
    for qup in q_updates:
        if (
            not isinstance(qup, dict)
            or not isinstance(qup.get("id"), str)
            or not qup["id"].strip()
        ):
            raise ValueError("Each quantity needs a non-empty string id")
        qid = qup["id"].strip()
        qitem = {"id": qid, **copy.deepcopy(_QUANTITY_DEFAULTS), **quantities.get(qid, {})}
        for fname, fval in qup.items():
            if fname == "id":
                continue
            if fname not in qitem:
                raise ValueError(f"Invalid quantity field: {fname}")
            if fname == "required":
                if not isinstance(fval, bool):
                    raise ValueError("quantity.required must be boolean")
            elif fname == "precision":
                if fval is not None and (isinstance(fval, bool) or not isinstance(fval, int)):
                    raise ValueError("quantity.precision must be integer or null")
            elif fname == "destinations":
                if not isinstance(fval, list) or any(
                    not isinstance(d, str) or not d.strip() for d in fval
                ):
                    raise ValueError("quantity.destinations must be non-empty strings")
                fval = [d.strip() for d in fval]
            elif fname == "role":
                if fval not in _ROLES:
                    raise ValueError(f"Invalid quantity role: {fval}")
            else:
                if not isinstance(fval, str):
                    raise ValueError(f"quantity.{fname} must be a string")
                if fname == "source_path" and fval.strip():
                    fval = _resolve_one_path(state, fval)
            qitem[fname] = fval
        quantities[qid] = qitem

    decisions = copy.deepcopy(state.decisions)
    d_updates = args.get("decisions", [])
    if not isinstance(d_updates, list):
        raise TypeError("decisions must be an array")
    for dup in d_updates:
        if (
            not isinstance(dup, dict)
            or not isinstance(dup.get("id"), str)
            or not dup["id"].strip()
        ):
            raise ValueError("Each decision needs a non-empty string id")
        did = dup["id"].strip()
        ditem = {"id": did, **copy.deepcopy(_DECISION_DEFAULTS), **decisions.get(did, {})}
        for fname, fval in dup.items():
            if fname == "id":
                continue
            if fname not in ditem:
                raise ValueError(f"Invalid decision field: {fname}")
            if fname == "has_conflict":
                if not isinstance(fval, bool):
                    raise ValueError("decision.has_conflict must be boolean")
            elif fname == "evidence_status":
                if fval not in _EVIDENCE_STATUSES:
                    raise ValueError(f"Invalid decision evidence_status: {fval}")
            elif fname == "destinations":
                if not isinstance(fval, list) or any(
                    not isinstance(d, str) or not d.strip() for d in fval
                ):
                    raise ValueError("decision.destinations must be non-empty strings")
                fval = [d.strip() for d in fval]
            else:
                if not isinstance(fval, str):
                    raise ValueError(f"decision.{fname} must be a string")
            ditem[fname] = fval
        decisions[did] = ditem

    paths = _resolve_paths(state, args.get("deliverables", []))
    deliverables = list(dict.fromkeys(state.deliverables + paths))
    notes = args.get("notes", state.notes)
    if not isinstance(notes, str):
        raise TypeError("notes must be a string")
    ledger = {
        "constraints": constraints,
        "deliverables": deliverables,
        "notes": notes,
        "quantities": quantities,
        "decisions": decisions,
    }
    result = await _execute(session, state, _persist, ledger=ledger)
    if result["ok"]:
        state.constraints = constraints
        state.deliverables = deliverables
        state.notes = notes
        state.quantities = quantities
        state.decisions = decisions
    return result


async def collect_workspace_recon(session: Any, state: GuardState) -> str:
    """Collects a zero-token workspace file, drawing-sheet, and Python package summary."""
    if not hasattr(session, "exec"):
        return ""
    res = await _execute(session, state, _workspace_recon_op)
    if not res.get("ok"):
        return ""
    lines: list[str] = []
    files = res.get("files") or []
    images = res.get("images") or []
    pkgs = res.get("packages") or []
    if files:
        lines.append("Workspace files detected: " + ", ".join(str(x) for x in files[:36]))
        if len(files) > 36:
            lines.append(f"  (+{len(files) - 36} additional files)")
    if images:
        lines.append(
            "Visual drawing/image files (inspect directly with read_file): "
            + ", ".join(str(x) for x in images)
        )
    if pkgs:
        lines.append("Available Python libraries: " + ", ".join(str(x) for x in pkgs))
    return "\n".join(lines)


def _entry_fingerprint(entry: dict[str, Any]) -> str:
    clean_builtins = [
        {k: v for k, v in b.items() if k not in ("_reg_digests", "_is_static_literal")}
        if isinstance(b, dict)
        else b
        for b in (entry.get("builtin_checks") or ())
    ]
    spec_obj = {
        "builtin_checks": clean_builtins,
        "python_code": str(entry.get("python_code") or "").strip(),
        "script_path": str(entry.get("script_path") or "").strip(),
        "frozen_script_sha256": str(entry.get("_frozen_script_sha256") or ""),
    }
    return hashlib.sha256(
        json.dumps(spec_obj, sort_keys=True, ensure_ascii=True).encode()
    ).hexdigest()


async def run_engineering_checks_direct(
    session: Any,
    state: GuardState,
    args: dict[str, Any],
    *,
    from_model_tool: bool = False,
) -> dict[str, Any]:
    """Executes and registers independent engineering checks bound to deliverable SHA-256 digests."""
    raw_paths = args.get("paths")
    targets = _resolve_paths(state, raw_paths) if raw_paths else list(state.deliverables)
    cid = str(args.get("check_id") or f"check_{len(state.registered_checks) + 1}").strip()
    builtin_checks = args.get("builtin_checks")
    if builtin_checks is not None and not isinstance(builtin_checks, list):
        raise TypeError("builtin_checks must be an array of check objects")
    py_code = str(args.get("python_code") or "").strip()
    sc_path = str(args.get("script_path") or "").strip()
    if not builtin_checks and not py_code and not sc_path:
        raise ValueError(
            "Provide at least one of builtin_checks, python_code, or script_path"
        )
    b_copy = copy.deepcopy(builtin_checks or [])
    static_literal = bool(
        b_copy
        and not py_code
        and not sc_path
        and not any(isinstance(b, dict) and b.get("data_path") for b in b_copy)
    )
    entry: dict[str, Any] = {
        "check_id": cid,
        "builtin_checks": b_copy,
        "python_code": py_code,
        "script_path": sc_path,
        "static_literal": static_literal,
    }
    has_prior_failures = bool(
        isinstance(state.last_check_report, dict)
        and state.last_check_report.get("failed_hard")
    )
    locked_phase = bool(
        state.in_verify
        or state.in_repair
        or (from_model_tool and has_prior_failures)
    )
    updated_reg = (
        {}
        if (args.get("replace") and not locked_phase)
        else copy.deepcopy(state.registered_checks)
    )
    store_key = cid
    if locked_phase and cid in updated_reg:
        if _entry_fingerprint(entry) == _entry_fingerprint(updated_reg[cid]):
            store_key = ""
        else:
            suffix_idx = 1
            while f"{cid}__extra_{suffix_idx}" in updated_reg:
                suffix_idx += 1
            store_key = f"{cid}__extra_{suffix_idx}"
            entry["check_id"] = store_key
    if store_key:
        updated_reg[store_key] = entry
    report = await _execute(
        session,
        state,
        _run_checks_op,
        targets,
        check_spec={"entries": list(updated_reg.values())},
    )
    if "checks" not in report:
        return {
            "ok": False,
            "reason": report.get("reason", "Engineering check execution failed"),
            "checks": [],
            "failed_hard": [report.get("reason", "Engineering check execution failed")],
        }
    for rkey, rsrc in (report.get("script_sources") or {}).items():
        if rkey in updated_reg and isinstance(rsrc, str):
            updated_reg[rkey].setdefault("_frozen_script_code", rsrc)
            updated_reg[rkey].setdefault(
                "_frozen_script_sha256",
                hashlib.sha256(rsrc.encode("utf-8")).hexdigest(),
            )
    if store_key:
        cur_digs = dict(report.get("digests") or {})
        entry["registered_digests"] = cur_digs
        bl_map: dict[str, list[Any]] = dict(entry.get("_baseline_limits") or {})
        for chk_item in report.get("checks") or ():
            if (
                isinstance(chk_item, dict)
                and chk_item.get("hard", True)
                and isinstance(chk_item.get("limit"), (int, float))
                and not isinstance(chk_item.get("limit"), bool)
                and chk_item.get("op")
                and str(chk_item.get("id") or "")
            ):
                bl_map.setdefault(
                    str(chk_item["id"]), [str(chk_item["op"]), float(chk_item["limit"])]
                )
        if bl_map:
            entry["_baseline_limits"] = bl_map
        for b_item in entry["builtin_checks"]:
            if isinstance(b_item, dict):
                is_lit = not bool(b_item.get("data_path"))
                b_item["_is_static_literal"] = is_lit
                if is_lit:
                    b_item.setdefault("_reg_digests", cur_digs)
        updated_reg[store_key] = entry
    report.pop("script_sources", None)
    state.registered_checks = updated_reg
    state.last_check_report = report
    return report


async def reverify_registered_checks(
    session: Any, state: GuardState, paths: list[str] | None = None
) -> dict[str, Any]:
    """Re-executes all registered independent engineering checks against current deliverables."""
    if not state.registered_checks:
        return {"ok": True, "digests": {}, "checks": [], "failed_hard": []}
    targets = _resolve_paths(state, paths) if paths else list(state.deliverables)
    report = await _execute(
        session,
        state,
        _run_checks_op,
        targets,
        check_spec={"entries": list(state.registered_checks.values())},
    )
    if "checks" not in report:
        report = {
            "ok": False,
            "digests": {},
            "checks": [],
            "failed_hard": [report.get("reason", "Post-repair check execution failed")],
        }
    report.pop("script_sources", None)
    state.last_check_report = report
    return report


async def handle_guard_tool(
    session: Any, state: GuardState, name: str, args: dict[str, Any]
) -> str:
    try:
        if name == "ledger_upsert":
            result = await _upsert(session, state, args)
        elif name == "audit_deliverables":
            result = await audit_deliverables_direct(session, state, args.get("paths"))
        elif name == "snapshot_incumbent":
            result = await snapshot_incumbent_direct(session, state, args.get("paths"))
        elif name == "run_engineering_checks":
            result = await run_engineering_checks_direct(
                session, state, args, from_model_tool=True
            )
        else:
            result = {"ok": False, "reason": f"Unknown guard tool: {name}"}
    except (TypeError, ValueError) as exc:
        result = {"ok": False, "reason": str(exc)}
    return json.dumps(result, ensure_ascii=False)
