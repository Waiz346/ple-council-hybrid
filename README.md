# ple-council-hybrid

Agent harness for Physical-Engineering's Last Exam (PLE), built on the PLE serve protocol v1 WebSocket bridge (`taskbridge.py`) with executable physical-invariant checks, multimodal drawing reading, cross-file claim reconciliation, SHA-256 paired rollback, failure- and objection-aware finalization across tested exit paths, and optional pre-request cost reservation.

## Architecture

- `serve.py`: Async WebSocket harness server built on `taskbridge.py` and `openai.AsyncOpenAI`. Supports SSE streaming Chat Completions with `/v1/responses` fallback, adaptive HTTP 400 parameter and vision fallback, Claude `cache_control: ephemeral` breakpoints, Gemini `extra_content` thought-signature preservation, zero-token initial workspace reconnaissance, multimodal `read_file` (`image/png`, `image/jpeg`, `image/webp`, `image/gif` inline content parts with `MAX_ACTIVE_IMAGES = 6` eviction), optional `CostBudgetTracker` stateful pre-dispatch USD reservations, and tiered MCP tool routing (`40,000` schema characters or `128` tools threshold switching to `mcp_find` and `mcp_call`).
- `engineering_guard.py`: Pure Python 3.12 standard-library verification and state-safety engine providing:
  - `ledger_upsert`: Persistent hard-constraint, cell-linked quantity, and compliance-decision ledger retained across `400,000`-token context compaction.
  - `audit_deliverables`: Deterministic format, schema, and formula-cache inspection across loose files, recursive `.zip` archives, and directory deliverables (`.xlsx` formula error tokens and empty caches, `.docx`, `.pptx`, `.pdf`, `.ifc`, `.py` AST, strict RFC 8259 `.json`/`.jsonl`/`.ndjson`, `.xml`/`.svg`, `.toml`, `.csv`, and banned OpenDocument extensions).
  - `run_engineering_checks`: Container-executed stdlib invariant checker supporting six domain-general engineering checks (`network_2d_connectivity`, `polyline_polygon_exclusion` with open-interval interior crossing and boundary-tangent control, `solid_3d_clash_and_joints` requiring positive cross-section dimensions and detecting cross- and same-service joint overlap, `point_to_network_reach_coverage`, `schedule_and_envelope_agreement` rejecting empty rows or any omitted scenario metric across all rows, and `equipment_inventory_reconciliation`) plus custom `python_code` or `script_path` execution requiring structured check IDs, boolean pass flags, finite numeric actual and limit fields, recomputed comparison operators, and non-zero deliverable byte-read provenance. Rejects conflicting inline and `data_path` geometry fields, freezes initial `script_path` source and baseline check limits against repair-time relaxation, and uses AST helper pruning, `zlib`/`lzma` payload compression, and staged `/tmp` execution bundles so remote commands stay under `6,500` characters across small and large segment counts (`2,873` to `4,857` raw characters up to `90` segments; `422`-character staged stub at `450` segments).
  - `reconcile_claims`: Cross-checks numeric quantities and compliance decisions quoted in memos and `final_message` against packaged `.xlsx`, `.json`, and `.csv` sources across Structural, Civil, Electrical, and Mechanical unit aliases.
  - `snapshot_incumbent` and `restore_incumbent`: Atomic space-bounded (`250 MiB` minimum free space, `100 MiB` cap) backup and restore in `/tmp/ple_work_<session>` paired by SHA-256 deliverable digests with locked check registrations, summary text, and ledger state.
- `finalist_search.py`: Opt-in (`ENABLE_FINALIST_CHECK = "0"` default) checkpointed finalist evaluator that re-evaluates rounded deliverable inputs via independent calculation hooks and resumes cleanly across container timeouts.
- `taskbridge.py`: PLE serve protocol v1 WebSocket client and MCP Streamable HTTP helper.
- `submission.yaml`: Competition entry manifest targeting `google-cloud/gemini-4-hydrogen` for Stage 2 evaluation, switchable in one line to `google-cloud/gemini-4-neon`, `google-cloud/gemini-3.8-flash`, or `google-cloud/claude-opus-5-5` (set `REASONING_EFFORT: "max"`).

## Runtime safeguards

1. Hard-feasibility priority: addresses PLE's paper-score feasibility gate (`s = 0.4 * p + 0.6 * G * O'`) and task-specific spatial or clash gates by auditing actual declared deliverables on disk at the `50%` worker turn checkpoint, enforcing explicit natural-language plus machine-field engineering determinations, and prioritizing physical feasibility before objective refinement.
2. Read-only parallel tool batching: contiguous read-only calls (`read_file`, `mcp_find`, `audit_deliverables`, and `read_only` MCP tools) execute concurrently under `asyncio.Semaphore(6)` while preserving deterministic image attachment order; tools that mutate container files or `GuardState` (`bash`, `write_file`, `edit_file`, `ledger_upsert`, `snapshot_incumbent`, `run_engineering_checks`, `finalist_checkpoint`, and mutating or irreversible MCP tools) run sequentially in emission order.
3. Evidence-locked Blind Verifier: runs in a fresh context (`VERIFY_MAX_TURNS = 32`) with zero-token workspace recon and file-backed `run_engineering_checks`. Shell inspection (`bash`) and inline static literal checks without `data_path` never satisfy verification, non-zero Python or pytest assertions record hard verifier failures even after earlier passing commands, prior registered checks freeze initial `script_path` code and baseline numeric limits against `replace=True`, check-ID overwrites, or checker-script threshold edits, static literal inputs invalidate per item when deliverable SHA-256 digests change, and `VERDICT: PASS` downgrades to `Verification Unconfirmed` whenever pinned ledger hard constraints or explicit quantitative/spatial prompt bounds remain uncovered by measured checks (unmodeled qualitative rubric criteria remain outside deterministic check coverage).
4. SHA-256 paired repair, normalized rollback, by-ID re-verification, and failure-aware exit gate: stages candidate repairs without overwriting `session.final_message`, normalizes relative and absolute deliverable paths against `workdir` on backup and restore, re-executes `audit_deliverables`, all locked engineering checks (`$0` LLM cost), failed verifier assertions, and `reconcile_claims`, rolls back repairs that corrupt syntax, increase failure count, or break previously passing check IDs, retains pending textual `VERDICT: FAIL` objections as `Verification Unconfirmed` if repair skips or makes no verified fix, and strips contradictory success claims across normal, checked fast-path, low-time, timeout, budget stop, interrupted repair, or partial-fix exits whenever a registered hard failure remains.
5. Optional stateful pre-dispatch budget reservation: when `MAX_TASK_COST_USD` is set to a positive value (for example via local runner injection into an evaluation clone), `CostBudgetTracker` holds an active reservation for worst-case call cost (including tool schemas and active images) plus verifier holdback before SSE dispatch and halts on budget exhaustion, SSE server error events, mid-stream connection drops, or missing usage telemetry (`STRICT_COST_USAGE = "1"`), while `scripts/wsl_run_single_problem.sh` holds the full allocated task allowance on interrupted or null-token runs until explicitly reconciled. Unmodified `submission.yaml` leaves `MAX_TASK_COST_USD` unset for Stage 2 evaluation.

## Artifacts and branch provenance

- `artifacts/` preserves the single historical public dev export (`1/29` dev tasks: `heat-rejection-life-cycle-cost`, official reward `0.678571`, produced by `google-cloud/gemini-4-hydrogen` on commit `c96658a`).
- Branch `verified-0.679-hydrogen` (`3ed0826`) is the frozen code-matching reference for that `c96658a` artifact export (`0.678571 / 29 = 0.023399` across all `29` dev tasks if evaluated unchanged), and branch `v4-astra-fixes` (`7efc83f`) preserves the frozen V4 baseline used by the three `--no-export` Gemini 3.8 Flash diagnostic trials (`950bcca`).
- Branch `v5-final-offline` contains the offline-verified V5 development candidate (`$0.00` remaining cloud budget; V5 live task scores and cloud costs are unmeasured, and no V5 artifacts have been manufactured or relabeled in `artifacts/`).

## Configuration

Environment variables in `submission.yaml` (plus optional local runner caps):

| Variable | Default in `submission.yaml` | Purpose |
|---|---|---|
| `REASONING_EFFORT` | `"high"` | Reasoning level requested from the model (`"max"` recommended for Claude) |
| `MAX_OUTPUT_TOKENS` | `"32000"` | Upper bound on per-turn output tokens |
| `COMPACT_AT_TOKENS` | `"400000"` | Vision- and tool-schema-aware prompt token threshold triggering ledger-pinned compaction |
| `WORKER_MAX_TURNS` | `"140"` | Maximum primary worker turns (`50%` on-disk deliverable checkpoint, `85%` wrap-up notice) |
| `VERIFY_MAX_TURNS` | `"32"` | Maximum Blind Verifier turns per verification round |
| `MAX_VERIFY_ROUNDS` | `"1"` | Maximum Blind Verifier and staged repair rounds (`"0"` disables verification) |
| `ENABLE_FINALIST_CHECK` | `"0"` | Enables `finalist_checkpoint` rounded-input search tool when `"1"` |
| `MAX_TASK_COST_USD` | unset (`"0"` = unlimited) | Optional hard per-task USD spend cap enforced pre-dispatch |

## Verification

Validate syntax, Ruff checks, offline unit/regression tests, and WebSocket protocol + cancellation suites from the workspace root:

```bash
python -m py_compile my-harness/serve.py my-harness/engineering_guard.py my-harness/finalist_search.py
ruff check my-harness/serve.py my-harness/engineering_guard.py my-harness/finalist_search.py
pytest tests -q
python tests/mock_evaluator.py --harness my-harness --mock-llm --suite full
python tests/mock_evaluator.py --harness my-harness --mock-llm --suite cancel
```

Run the official PLE submission kit check inside WSL 2 / Linux from the `ple/` directory:

```bash
uv run python -m kit check --cancel-test ../my-harness
uv run python -m kit artifacts ../my-harness
```

## License

Apache 2.0. See `LICENSE`.
