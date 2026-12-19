# ple-council-hybrid

Agent harness for Physical-Engineering's Last Exam (PLE), implementing the `OPT-A-LEAN-HYBRID` architecture on top of the `ple/sample_submissions/custom-openai` transport.

## Architecture

- `serve.py`: WebSocket server built on `taskbridge.py` and `openai.AsyncOpenAI`. Supports SSE streaming Chat Completions, automatic `/v1/responses` fallback, adaptive `max_tokens` / `reasoning_effort` / output-limit recovery on HTTP 400, Claude `cache_control: ephemeral` breakpoints, Gemini `extra_content` thought-signature preservation, and tiered MCP tool routing (direct functions up to 40,000 JSON characters and 128 total tools; `mcp_find` and `mcp_call` catalog mode for larger World MCP environments).
- `engineering_guard.py`: Python 3.12 standard-library module providing a persistent constraint ledger (`ledger_upsert`), deterministic deliverable validators (`audit_deliverables` for ZIP, XLSX formula error tokens, DOCX, PPTX, PDF, IFC, Python AST, JSON, CSV, and banned OpenDocument extensions), space-bounded incumbent backup and restore (`snapshot_incumbent` and `restore_incumbent`), and MCP mutability classification (`read_only`, `mutating`, `irreversible`).
- `taskbridge.py`: PLE serve protocol v1 WebSocket client and MCP Streamable HTTP helper.
- `submission.yaml`: Competition entry manifest defaulting to `google-cloud/gemini-4-neon`, switchable in one line to `google-cloud/claude-opus-5-5` (set `REASONING_EFFORT: "max"`) or `google-cloud/gemini-4-carbon`.

## Runtime safeguards

1. Hard-constraint focus: the system prompt targets PLE's `s = 0.4 * p + 0.6 * G * O'` scoring rule by requiring Python-backed numerical calculations, pinned hard constraints in the ledger, verified feasibility (`G = 1`) before optimization (`O'`), and grader-extractable Office, PDF, IFC, ZIP, or plain-text deliverables.
2. Read-only parallel tool batching: contiguous read-only tool calls (`read_file`, `mcp_find`, `audit_deliverables`, and `read_only` MCP tools) run concurrently under `asyncio.Semaphore(6)`. All mutating tools (`bash`, `write_file`, `edit_file`, `ledger_upsert`, `snapshot_incumbent`, and mutating or irreversible MCP tools) run sequentially in emission order.
3. Ledger-pinned compaction: when long conversations are summarized, the formatted constraint ledger (`render_ledger_anchor`) is appended to the summary message so numeric bounds, units, and deliverable paths remain in context.
4. Irreversible MCP tracking: MCP calls classified as `irreversible` (such as sending emails or closing cases) are recorded in `GuardState.irreversible_mcp_calls` and logged.
5. Fresh-context Blind Verifier and rollback repair loop: after the primary worker finishes non-trivial tasks, a read-only verifier reviews the raw task instruction, source files, deterministic audit output, and deliverables on disk for up to `MAX_VERIFY_ROUNDS` (default `2`). Before repairs, verified deliverables are snapshotted; if a repair breaks deterministic deliverable checks, the harness restores the incumbent snapshot. Trivial single-file smoke or MCP tasks bypass the verification loop automatically.

## Configuration

Optional environment variables in `submission.yaml`:

| Variable | Default | Purpose |
|---|---|---|
| `REASONING_EFFORT` | `"high"` (`"max"` for Claude/GLM if unset) | Reasoning level requested from the model |
| `MAX_OUTPUT_TOKENS` | `"32000"` | Upper bound on per-turn output tokens |
| `COMPACT_AT_TOKENS` | `"180000"` | Prompt token threshold that triggers context compaction |
| `MAX_VERIFY_ROUNDS` | `"2"` | Maximum Blind Verifier and repair rounds (`"0"` disables verification) |

## Verification

Validate `submission.yaml` and syntax:

```bash
python -m py_compile serve.py engineering_guard.py
python -c "import sys; sys.path.insert(0, '../ple'); from kit import spec; print(spec.load('.'))"
```

Run the PLE submission kit check and dev-set evaluation from the `ple/` repository root (inside WSL 2 on Windows):

```bash
uv run python -m kit check ../my-harness
uv run python eval/run.py ../my-harness --env-file local.env
```

## License

Apache 2.0. See `LICENSE`.
