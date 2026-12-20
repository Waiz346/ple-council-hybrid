"""Constraint ledger, container-side deliverable checks, and incumbent recovery."""

import base64
import inspect
import json
import os
import posixpath
import re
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
    has_snapshot: bool = False
    snapshot_paths: list[str] = field(default_factory=list)
    last_audit: dict[str, Any] | None = None
    irreversible_mcp_calls: list[str] = field(default_factory=list)


_STATUSES = ("unknown", "pass", "fail")
_DEFAULTS = {
    "description": "",
    "hard": True,
    "source": "",
    "unit": "",
    "bound": "",
    "status": "unknown",
    "evidence": "",
}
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
_PATHS = {"type": "array", "items": {"type": "string"}}


def _tool(name, description, properties):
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
        "Add or update constraints by ID, merge deliverable paths, or replace notes.",
        {
            "constraints": {"type": "array", "items": _CONSTRAINT},
            "deliverables": _PATHS,
            "notes": {"type": "string"},
        },
    ),
    _tool(
        "audit_deliverables",
        "Check files for missing content and format errors. Defaults to all ledger deliverables.",
        {"paths": _PATHS},
    ),
    _tool(
        "snapshot_incumbent",
        "Audit and back up files before revision. Defaults to all ledger deliverables.",
        {"paths": _PATHS},
    ),
]
_GUARD_NAMES = frozenset(tool["function"]["name"] for tool in GUARD_TOOL_SPECS)


def is_guard_tool(name: str) -> bool:
    return name in _GUARD_NAMES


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
    if max_chars <= 0 or not (state.constraints or state.deliverables or state.notes):
        return ""
    lines = ["## Pinned Engineering Constraint Ledger"]
    if state.deliverables:
        lines.append("Deliverables: " + ", ".join(state.deliverables))
    for key, item in sorted(state.constraints.items(), key=lambda pair: not pair[1].get("hard", True)):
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
    if state.notes:
        lines.append("Notes: " + state.notes)
    text = "\n".join(lines)
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def _resolve_paths(state, paths):
    if not isinstance(paths, list) or any(not isinstance(p, str) or not p.strip() for p in paths):
        raise ValueError("Expected an array of non-empty file paths")
    path = posixpath if state.workdir.startswith("/") else os.path
    return list(dict.fromkeys(path.normpath(path.join(state.workdir, p)) for p in paths))


# These functions are sent as source. Keep their imports and dependencies local
# so each command runs in a fresh interpreter with no harness files installed.
def _container_main(operation, payload):
    import json
    import re
    import tempfile
    from pathlib import Path

    try:
        data = json.loads(payload)
        cwd = Path.cwd()
        targets = {}
        for name in data["paths"]:
            # The simulator advertises /app but runs commands in its own sandbox.
            if data["workdir"] == "/app" and name.startswith("/app/"):
                targets[name] = cwd / name[5:]
            else:
                targets[name] = Path(name)
        if data["session_id"] is None:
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
            result = operation(root, data.get("ledger", targets))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        result = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(result))


def _persist(root, ledger):
    import json
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(dir=root) as staging:
        pending = Path(staging) / "requirements.json"
        pending.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(root / pending.name)
    return {"ok": True, "constraints": len(ledger["constraints"]), "deliverables": ledger["deliverables"]}


def _audit(targets):
    import ast
    import csv
    import json
    import re
    import shutil
    import tempfile
    import zipfile
    from pathlib import Path

    max_zip_bytes = 100 * 1024 * 1024
    max_zip_members = 100
    max_listed_members = 50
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
        "xml",
        "svg",
        "css",
        "js",
        "ts",
        "tsv",
        "log",
        "rst",
        "tex",
        "toml",
        "ini",
        "cfg",
        "sql",
        "sh",
        "jsonl",
        "ndjson",
        "ipynb",
        "m",
        "r",
        "c",
        "h",
        "cpp",
        "java",
    }
    formula_error = re.compile(rb"#REF!|#DIV/0!|#VALUE!|#NAME\?|#N/A|#NUM!|#NULL!|Err:", re.IGNORECASE)
    odf_msg = "Unsupported OpenDocument format; PLE graders only extract .docx/.xlsx/.pptx/.pdf/text"

    def check_archive(path, fmt, issues, members=None, depth=0):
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
                if depth > 0 or len(files) > max_zip_members or total_uncompressed > max_zip_bytes:
                    return
                staging = tempfile.mkdtemp(prefix="ple_zip_audit_")
                try:
                    extracted = 0
                    for idx, entry in enumerate(files):
                        mname = entry.filename
                        mfmt = Path(mname).suffix.lower().lstrip(".")
                        missues = []
                        if mfmt in ("odt", "ods", "odp"):
                            missues.append(odf_msg)
                        elif entry.file_size == 0:
                            missues.append("Empty file")
                        else:
                            mpath = Path(staging) / (f"member_{idx}.{mfmt}" if mfmt else f"member_{idx}")
                            try:
                                msize = 0
                                with archive.open(entry) as src, mpath.open("wb") as dst:
                                    while chunk := src.read(65536):
                                        msize += len(chunk)
                                        extracted += len(chunk)
                                        if extracted > max_zip_bytes:
                                            raise ValueError("ZIP uncompressed payload exceeds 100 MiB guard")
                                        dst.write(chunk)
                                if msize == 0:
                                    missues.append("Empty file")
                                else:
                                    validate(mpath, mfmt, msize, missues, depth + 1)
                            except Exception as exc:  # noqa: BLE001 - isolate member failures
                                missues.append(f"{type(exc).__name__}: {exc}")
                        issues.extend(f"zip member '{mname}': {issue}" for issue in missues)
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
                    if name != "xl/sharedStrings.xml" and not re.fullmatch(r"xl/worksheets/[^/]+\.xml", name):
                        continue
                    with archive.open(entry) as stream:
                        overlap = b""
                        while chunk := stream.read(65536):
                            block = overlap + chunk
                            match = formula_error.search(block)
                            if match:
                                issues.append(f"Excel formula error {match[0].decode()} in {name}")
                                break
                            overlap = block[-7:]

    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    def validate(path, fmt, size, issues, depth=0):
        if fmt in office or fmt == "zip":
            check_archive(path, fmt, issues, depth=depth)
        elif fmt in ("pdf", "ifc"):
            with path.open("rb") as stream:
                head = stream.read(1024)
                stream.seek(max(0, size - 4096))
                tail = stream.read()
                if fmt == "pdf":
                    if b"%PDF-" not in head or b"%%EOF" not in tail:
                        issues.append("Missing PDF header or %%EOF")
                else:
                    if not re.search(rb"(?<!END-)ISO-10303-21;", head) or b"END-ISO-10303-21;" not in tail:
                        issues.append("Missing IFC header or trailer")
                    stream.seek(0)
                    entity = re.compile(rb"^\s*#\d+\s*=\s*IFC")
                    if not any(entity.match(line) for line in stream):
                        issues.append("Missing IFC entity")
        elif fmt == "py":
            ast.parse(path.read_text(encoding="utf-8"))
        elif fmt == "json":
            json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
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

    checked, all_issues = [], []
    for name, path in targets.items():
        issues = []
        members = [] if path.suffix.lower() == ".zip" else None
        fmt = path.suffix.lower().lstrip(".")
        exists, size = False, 0
        if fmt in ("odt", "ods", "odp"):
            issues.append(odf_msg)
        try:
            exists = path.is_file()
            if not exists:
                issues.append("Missing file")
            else:
                size = path.stat().st_size
                if size == 0:
                    issues.append("Empty file")
                elif fmt == "zip":
                    check_archive(path, fmt, issues, members=members, depth=0)
                else:
                    validate(path, fmt, size, issues, depth=0)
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
        if members is not None:
            record["members"] = members
        checked.append(record)
        all_issues.extend(f"{name}: {issue}" for issue in issues)
    return {"ok": not all_issues, "checked": checked, "issues": all_issues}


def _snapshot(root, targets):
    import hashlib
    import json
    import shutil
    import tempfile
    from pathlib import Path

    free = shutil.disk_usage(tempfile.gettempdir()).free
    if free < 250 * 1024 * 1024:
        return {"ok": False, "reason": "insufficient_free_space"}
    sizes = {name: path.stat().st_size for name, path in targets.items()}
    total = sum(sizes.values())
    if total > 100 * 1024 * 1024:
        return {"ok": False, "reason": "backup_too_large"}

    backup = root / "incumbent_backup"
    with tempfile.TemporaryDirectory(dir=root) as staging:
        pending = Path(staging) / "pending"
        pending.mkdir()
        manifest = {}
        for index, (name, path) in enumerate(targets.items()):
            stored = pending / f"{index}_{path.name}"
            shutil.copy2(path, stored)
            if stored.stat().st_size != sizes[name]:
                raise ValueError(f"File changed during snapshot: {name}")
            with stored.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            manifest[stored.name] = {"path": name, "size": sizes[name], "sha256": digest}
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
    return {"ok": True, "backed_up": list(targets), "total_bytes": total, "free_bytes": free}


def _restore(root, targets):
    import hashlib
    import json
    import shutil
    import tempfile
    from pathlib import Path

    backup = root / "incumbent_backup"
    manifest = json.loads((backup / "manifest.json").read_text(encoding="utf-8"))
    expected = {f"{i}_{path.name}": name for i, (name, path) in enumerate(targets.items())}
    if not expected or set(manifest) != set(expected):
        raise ValueError("Snapshot manifest does not match snapshot paths")

    def verify(path, entry):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != entry["size"] or digest != entry["sha256"]:
            raise ValueError(f"Size or SHA-256 mismatch: {entry['path']}")

    restored, issues = [], []
    with tempfile.TemporaryDirectory(dir=root) as staging:
        # Verify all staged copies before replacing any destination. A cross-device
        # rename must fail safely rather than write a partial file in the workdir.
        for stored, name in expected.items():
            entry = manifest[stored]
            if entry["path"] != name:
                raise ValueError(f"Unexpected destination for {stored}")
            pending = Path(staging) / stored
            shutil.copy2(backup / stored, pending)
            verify(pending, entry)
        for stored, name in expected.items():
            path = targets[name]
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                (Path(staging) / stored).replace(path)
                verify(path, manifest[stored])
                restored.append(name)
            except (OSError, ValueError) as exc:
                issues.append(f"{name}: {exc}")
    return {"ok": not issues, "restored": restored, "issues": issues}


async def _execute(session, state, operation, paths=(), **fields):
    """Send one standalone operation. Read-only audits need no scratch directory."""
    payload = json.dumps(
        {
            "session_id": None if operation is _audit else state.session_id,
            "workdir": state.workdir,
            "paths": paths,
            **fields,
        }
    )
    source = (
        inspect.getsource(operation)
        + "\n"
        + inspect.getsource(_container_main)
        + f"\n_container_main({operation.__name__}, {payload!r})"
    ).encode("utf-8")
    # Keep long validators below the Windows cmd shim's command-line limit.
    if len(source) > 5800:
        packed = base64.b64encode(zlib.compress(source))
        source = f"import base64,zlib; exec(zlib.decompress(base64.b64decode({packed!r})))".encode()
    encoded = base64.b64encode(source).decode("ascii")
    command = f'''-c "import base64; exec(base64.b64decode('{encoded}').decode('utf-8'))"'''
    response = await session.exec("python3 " + command)
    if response.get("exit_code") in (127, 9009):
        response = await session.exec("python " + command)
    output = response.get("output", "").strip()
    if response.get("timed_out"):
        return {"ok": False, "reason": "Container command timed out"}
    if response.get("truncated"):
        return {"ok": False, "reason": "Container output truncated"}
    if response.get("exit_code") or not response.get("ok", True):
        return {"ok": False, "reason": response.get("error") or output[-500:] or "Container command failed"}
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
            result = {"ok": False, "checked": [], "issues": [result["reason"]]}
    else:
        result = {"ok": True, "checked": [], "issues": []}
    state.last_audit = result
    return result


async def snapshot_incumbent_direct(
    session: Any, state: GuardState, paths: list[str] | None = None
) -> dict[str, Any]:
    audit = await audit_deliverables_direct(session, state, paths)
    if not audit["ok"] or not audit["checked"]:
        return {"ok": False, "reason": "audit_failed_or_empty", "audit": audit}
    targets = [entry["path"] for entry in audit["checked"]]
    result = await _execute(session, state, _snapshot, targets)
    if result["ok"]:
        state.has_snapshot = True
        state.snapshot_paths = targets
    return result


async def restore_incumbent(session: Any, state: GuardState) -> dict[str, Any]:
    if not state.has_snapshot:
        return {"ok": False, "reason": "no_snapshot"}
    result = await _execute(session, state, _restore, state.snapshot_paths)
    if "restored" not in result:
        return {"ok": False, "restored": [], "issues": [result["reason"]]}
    return result


async def _upsert(session, state, args):
    constraints = state.constraints.copy()
    updates = args.get("constraints", [])
    if not isinstance(updates, list):
        raise TypeError("constraints must be an array")
    for update in updates:
        if not isinstance(update, dict) or not isinstance(update.get("id"), str) or not update["id"].strip():
            raise ValueError("Each constraint needs a non-empty string id")
        key = update["id"]
        item = {"id": key, **_DEFAULTS, **constraints.get(key, {})}
        for field_name, value in update.items():
            if field_name not in item or not isinstance(value, bool if field_name == "hard" else str):
                raise ValueError(f"Invalid constraint field: {field_name}")
            item[field_name] = value
        if item["status"] not in _STATUSES:
            raise ValueError(f"Invalid constraint status for {key}")
        constraints[key] = item
    paths = _resolve_paths(state, args.get("deliverables", []))
    deliverables = list(dict.fromkeys(state.deliverables + paths))
    notes = args.get("notes", state.notes)
    if not isinstance(notes, str):
        raise TypeError("notes must be a string")
    ledger = {"constraints": constraints, "deliverables": deliverables, "notes": notes}
    result = await _execute(session, state, _persist, ledger=ledger)
    if result["ok"]:
        state.constraints = constraints
        state.deliverables = deliverables
        state.notes = notes
    return result


async def handle_guard_tool(session: Any, state: GuardState, name: str, args: dict[str, Any]) -> str:
    try:
        if name == "ledger_upsert":
            result = await _upsert(session, state, args)
        elif name == "audit_deliverables":
            result = await audit_deliverables_direct(session, state, args.get("paths"))
        elif name == "snapshot_incumbent":
            result = await snapshot_incumbent_direct(session, state, args.get("paths"))
        else:
            result = {"ok": False, "reason": f"Unknown guard tool: {name}"}
    except (TypeError, ValueError) as exc:
        result = {"ok": False, "reason": str(exc)}
    return json.dumps(result, ensure_ascii=False)
