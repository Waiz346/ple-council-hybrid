# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for OPT-A-LEAN-HYBRID (PLE Council Hybrid Harness): integrates
# compaction-proof constraint ledger, stdlib deliverable auditing, space-bounded
# incumbent rollback, irreversible MCP tracking, read-only parallel tool
# batching, and a fresh-context blind verifier repair loop.

"""OPT-A-LEAN-HYBRID engineering harness for OpenAI-compatible PLE endpoints.

Connects to `MODEL_BASE_URL` using `MODEL_API_KEY` and `MODEL_NAME`. Evolves
`custom-openai` with `engineering_guard` tools (`ledger_upsert`,
`audit_deliverables`, `snapshot_incumbent`), read-only parallel tool batching
(`asyncio.Semaphore(6)`), ledger-pinned context compaction, irreversible MCP
call logging, and a fresh-context Blind Verifier + rollback repair loop.

Optional environment variables: `MAX_OUTPUT_TOKENS` (default `32000`),
`COMPACT_AT_TOKENS` (default `180000`), `REASONING_EFFORT` (default `max` for
Claude, GLM, GPT-6 and DeepSeek-V4, `high` for other models),
`MAX_VERIFY_ROUNDS` (default `2`), `VERIFY_MIN_TURNS` (default `2`),
`VERIFY_MAX_TURNS` (default `24`), `REPAIR_MAX_TURNS` (default `40`), and
`MODEL_TIMEOUT_SEC` (default `1800`).
"""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import re
import sys
import types
from typing import Any

import engineering_guard
import finalist_search
import openai
import taskbridge

MODEL = os.environ.get("MODEL_NAME", "")
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# OpenAI's GPT-6 models only support function tools combined with
# reasoning_effort on the Responses API. Other models also switch to
# /v1/responses if /v1/chat/completions returns a 400 directing them there.
RESPONSES_MODELS = ("gpt-6",)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
# Claude reuses a cached prompt prefix only where a request marks one
# (marked()); other models cache on their own.
CACHE_MARK = "claude" in MODEL.lower()
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "180000"))
MAX_VERIFY_ROUNDS = int(os.environ.get("MAX_VERIFY_ROUNDS", "2"))
VERIFY_MIN_TURNS = int(os.environ.get("VERIFY_MIN_TURNS", "2"))
VERIFY_MAX_TURNS = int(os.environ.get("VERIFY_MAX_TURNS", "24"))
REPAIR_MAX_TURNS = int(os.environ.get("REPAIR_MAX_TURNS", "40"))
ENABLE_FINALIST_CHECK = os.environ.get(
    "ENABLE_FINALIST_CHECK", "0"
).strip().lower() in ("1", "true", "yes", "on")
READ_ONLY_CONCURRENCY = 6
TOOL_RESULT_CHARS = 30_000
# MCP tools are offered as functions up to this many characters of JSON in all
DIRECT_MCP_CHARS = 40_000
# functions one request may offer (OpenAI's limit), built-ins included
MAX_TOOLS = 128
KEEP_RECENT_RESULTS = 12
FINISH_MARGIN_SEC = 180
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word an error saying the conversation no longer fits (xAI's:
# "maximum prompt length is N but the request contains M tokens"). OpenAI's
# error for too many tools ("'tools': array too long") does not match.
CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.IGNORECASE,
)
# The context window and the prompt's share of it, as vLLM, OpenAI, Anthropic,
# Gemini and xAI word them in such an error.
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.IGNORECASE,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.IGNORECASE,
)
_FENCED_BLOCK_RE = re.compile(
    r"```.*?(?:```|$)|~~~.*?(?:~~~|$)", re.DOTALL
)
VERDICT_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+)*(?:[*_`]+\s*)*VERDICT\s*[*_`]*\s*:\s*(.*?)\s*$",
    re.IGNORECASE,
)
_VERDICT_TOKEN_RE = re.compile(
    r"^(?:[*_`]+\s*)*(PASS|FAIL)\b(.*)$",
    re.IGNORECASE,
)
_AMBIGUOUS_TAIL_RE = re.compile(
    r"\b(?:or|nor|vs\.?|versus|and/or|maybe|perhaps|unsure|unclear|indeterminate|unknown)\b"
    r"|(?:pass|fail)\s*/\s*(?:pass|fail)"
    r"|(?:^|\s)/(?:\s|$)"
    r"|\||\?",
    re.IGNORECASE,
)
_PASS_FLIPFLOP_RE = re.compile(
    r"\b(?:wait|actually|correction)\b.*\bfail\b",
    re.IGNORECASE,
)
_QUALIFIED_PASS_RE = re.compile(
    r"\b(?:conditional|contingent|provisional|partial|qualified|subject\s+to|pending|"
    r"provided(?:\s+that)?|assuming|unless|except|only\s+if|if\b|when\b|once\b|until\b|"
    r"after\b|before\b|but\b|however\b|although\b|though\b|yet\b|"
    r"must\b|need(?:s)?\s+to|should\b|require(?:s|d)?\b|"
    r"fix(?:ed|ing)?\b|correct(?:ed|ing|ion)?\b|updat(?:e|ed|ing)\b|recomput(?:e|ed|ing)\b|"
    r"chang(?:e|ed|ing)\b|revis(?:e|ed|ing)\b|resolv(?:e|ed|ing)\b|address(?:ed|ing)?\b|"
    r"missing\b|omitted\b|violat(?:e|es|ed|ion|ions)\b|exceed(?:s|ed)?\b)\b",
    re.IGNORECASE,
)
_FAIL_WORD_RE = re.compile(
    r"\b(?:fail|fails|failed|failing|failure|failures|defect|defects|violation|violations|"
    r"error|errors|invalid|incorrect|wrong)\b",
    re.IGNORECASE,
)
_NEGATED_FAIL_PREFIX_RE = re.compile(
    r"\b(?:0|zero|no|none|without|not)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)
_PASS_WORD_RE = re.compile(r"\b(?:pass|passes|passed)\b", re.IGNORECASE)
_NEGATED_PASS_PREFIX_RE = re.compile(
    r"(?:not|no|never|failed\s+to|fails\s+to|unable\s+to|cannot|can't|didn't|did\s+not|does\s+not|doesn't)\s+(?:\w+\s+){0,1}$",
    re.IGNORECASE,
)
MIN_OUTPUT = 1024  # the fewest output tokens to ask for
# characters an unread tool result keeps, however full the context
UNREAD_KEEP = 600
# tokens left free in the window, since tokenizers count a little differently
CONTEXT_MARGIN = 1024
# How endpoints word an error refusing a parameter or value outright, unlike one
# that names a smaller maximum.
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)"
    r"|extra (inputs|fields)|unexpected",
    re.IGNORECASE,
)
# The standard fields of a streamed tool call, of its function, and of a reply's
# delta. Any other field an endpoint sends goes back with the message: Gemini
# refuses a tool call without its thought signature, which comes in the call's
# extra_content.
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}

client = openai.AsyncOpenAI(
    base_url=os.environ.get("MODEL_BASE_URL"),
    api_key=os.environ.get("MODEL_API_KEY") or "none",
    max_retries=0,
    timeout=float(os.environ.get("MODEL_TIMEOUT_SEC", "1800")),
)

SYSTEM = """You are a senior physical-engineering specialist working inside an isolated Linux container with no internet \
access. Your tools act inside the container: bash (starts in {workdir}), read_file, write_file, edit_file, plus \
engineering guard tools (ledger_upsert, audit_deliverables, snapshot_incumbent).{mcp}

Fast-path rule:
- If the instruction explicitly says "Do not create any other files" or asks for a trivial single-file or single-MCP \
check, execute ONLY what is asked, create no extra files, and finish immediately.

Engineering discipline for full tasks:
- Hard-constraint cliff: constrained design tasks score s = 0.4 * p + 0.6 * G * O'. Violating ANY hard constraint \
(safety, code limit, geometry clash, required path/format) sets G = 0 and caps the score at 0.4. Satisfy and verify \
every hard constraint (G = 1) before optimizing objectives (O').
- Intake first: read the entire instruction, inspect all project files, and check all available MCP apps (email, \
documents, spreadsheets, CAD, tracking) before designing a solution.
- Pin requirements and cross-file claims early: use ledger_upsert to record every hard constraint (with units, numeric \
bounds, and source citations), every exact required deliverable container path (files or output directories), 3 to 10 \
governing summary/objective quantities (with authoritative source_path, zip_member, cell/key locator, unit, and \
destinations), and required written compliance decisions. Update constraint statuses (pass/fail) with quantitative \
evidence as you verify them; pinned entries survive context compaction.
- Document conflicts and disposition posture: resolve conflicting project documents using the contract's own order-of-\
precedence clause first; formally issued changes (addenda, ASIs, change directives) supersede earlier contract \
documents, while an RFI reply governs only when formally incorporated. Adopted codes set a legal minimum floor that \
project documents may exceed but never undercut; when unresolved, apply the stricter requirement and record the \
governing rule and open issue. For required engineering determinations and disposition memos, write the ordinary-\
language term, verified value with units, governing threshold, and explicit decision/action in the target document \
(plus any requested machine field); separate verified, assumed, and missing evidence and state the condition for \
release rather than approving on assumptions.
- Never do mental math: run python3 via bash for all numerical calculations, unit conversions, geometry/clash checks, \
and direct cross-checks. Preserve full precision until final comparisons and copy final summary tables directly from \
the packaged deliverables on disk so zero numbers drift after edits.
- Grader-extractable formats only: produce deliverables as .docx, .xlsx, .pptx, .pdf, .csv, .json, .py, .md, .txt, \
.yaml, .html, .xml, .ifc, or .zip using code (python3 libraries in the container). Never produce .odt, .ods, or .odp. \
When writing .xlsx formulas, populate cached values or recalculate via LibreOffice when available so value-only \
readers do not see empty cells. For executable .py deliverables, import and run them on test/problem inputs to verify \
interfaces, constraints, and runtime; for .ifc/CAD deliverables, verify spatial hierarchy, units, coordinates, and \
zero clashes with python3.
- Audit and snapshot: call audit_deliverables after writing deliverables to catch missing files, corrupt zips, Excel \
formula errors (#REF!, #DIV/0!, #VALUE!, #NAME?, #N/A, #NUM!), invalid PDF/IFC/JSON/Python syntax, or banned formats. \
Once feasible deliverables pass audit_deliverables, call snapshot_incumbent before optimization or major edits so \
verified files can be restored on regression.
- Gate irreversible MCP actions: do not invoke irreversible MCP actions (send_email, reply, submit, close_case, \
delete, approve, publish, finalize) until calculations and deliverables are verified.
- Stop any background processes you started before finishing. You have about {minutes} minutes in total; remaining \
time appears after tool results.

When the work is complete and verified, reply without calling a tool: list every deliverable container path, key \
computed values with units, compliance decisions, and any MCP actions taken. That final message is graded alongside \
your deliverable files."""

VERIFIER_SYSTEM = """You are an independent engineering reviewer (Blind Verifier) auditing completed deliverables \
inside a Linux container whose working directory is {workdir}. Do not create or change any file.

Your tools are strictly read-only (read_file, bash for read-only inspection and Python recalculation, \
audit_deliverables, and read-only MCP tools).{mcp}

Audit protocol:
1. Read the raw task instruction carefully. Do not blindly trust the constraint ledger or the worker's summary; check \
for omitted hard constraints, unit errors, missing deliverables, wrong container paths, or unperformed MCP actions.
2. Inspect actual source files and every deliverable on disk. Recompute critical numerical results, thin-margin hard \
constraints, safety factors, code checks, or file integrity with read-only python3 commands via bash whenever needed. \
Confirm that every number quoted in memos, schedules, and the worker's summary matches its authoritative source cell \
or file, and that required determinations state the term, value/units, threshold, and decision in ordinary language.
3. Verify that all deterministic audit checks pass (no corrupt archives, no Excel formula error tokens, valid PDF/IFC/\
JSON/Python, no .odt/.ods/.odp files) and that every hard constraint (G = 1) is satisfied.
4. End your response with a final line containing exactly:
   VERDICT: PASS
   if every hard constraint and deliverable requirement is met, OR:
   VERDICT: FAIL
   followed by a concise numbered list of concrete, actionable defects (exact file paths, constraint IDs, and expected \
vs. actual values)."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write concise technical \
notes that let you continue without them: what the task requires, every hard constraint and numeric bound/unit, what \
you found in files and MCP apps, every file you created or changed (exact container path and state), key computed \
values and decisions so far, and what remains to do. Be specific."""


def tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    required: List of required parameter names.
    **properties: Parameter JSON Schema definitions keyed by parameter name.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container and return its exit code and"
        " output. Each call starts a new shell in the working directory: only"
        " files persist between calls.",
        ["command"],
        command={"type": "string"},
        timeout_sec={
            "type": "integer",
            "description": (
                "Stop the command after this many seconds (default 120)."
            ),
        },
    ),
    tool(
        "read_file",
        "Read a text file from the task container.",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "write_file",
        "Create or overwrite a file in the task container; parent directories"
        " are created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={
            "type": "boolean",
            "description": (
                "Add to the end of the file instead (write a large file in"
                " parts)."
            ),
        },
    ),
    tool(
        "edit_file",
        "Replace exact text in a file. old_text must occur exactly once unless"
        " replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]
MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own tools that match"
        " a query.",
        ["query"],
        query={
            "type": "string",
            "description": "A tool name, or words describing what you need.",
        },
    ),
    tool(
        "mcp_call",
        "Run one of the task's own tools.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "The tool's name as listed."},
        arguments={"type": "object"},
    ),
]


def clip(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
  """Truncates `text` in the middle if it exceeds `limit` characters.

  Args:
    text: String to clip.
    limit: Maximum character length before truncation.

  Returns:
    The original string if within `limit`, or a middle-truncated string.
  """
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-(limit - head):]}"
  )


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  """Parses a tool call's arguments into a dict or returns an error string.

  Rewrites `call["arguments"]` as canonical JSON (`"{}"` when invalid) because
  endpoints reject conversations containing malformed tool-call arguments.

  Args:
    call: Tool-call dictionary with an `arguments` JSON string field.

  Returns:
    The parsed arguments dictionary, or an error string for the model.
  """

  def reject(constant):
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise TypeError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except (ValueError, TypeError) as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the"
        " call again"
    )


def unique_name(name: str, taken: Any) -> str:
  """Truncates `name` to 64 chars and appends `_2`, `_3`, ... if in `taken`.

  Args:
    name: Desired function name.
    taken: Collection or mapping of already-used function names.

  Returns:
    A unique function name of at most 64 characters.
  """
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


def visible(text: str) -> str:
  """Strips `<think>...</think>` reasoning blocks from `text`.

  Args:
    text: Assistant response content string.

  Returns:
    The trimmed response text with inline `<think>` blocks removed.
  """
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.DOTALL).strip()


def parse_verifier_verdict_status(text: str) -> str:
  """Parses a Blind Verifier reply into 'pass', 'fail', or 'indeterminate'.

  Strips fenced code blocks and Markdown blockquotes (`>`), rejects ambiguous
  tails (`VERDICT: PASS or FAIL`, `VERDICT: PASS?`) and conflicting multi-line
  verdicts, and requires a single unambiguous verdict outside quotations.

  Args:
    text: Visible reply string produced by the Blind Verifier.

  Returns:
    `'pass'`, `'fail'`, or `'indeterminate'`.
  """
  cleaned = visible(text or "").strip()
  if not cleaned:
    return "indeterminate"
  unquoted = _FENCED_BLOCK_RE.sub("", cleaned)
  lines = [
      ln for ln in unquoted.splitlines() if not ln.lstrip().startswith(">")
  ]
  if not lines:
    return "indeterminate"

  def _pass_tail_indicates_failure(segment: str) -> str:
    if _AMBIGUOUS_TAIL_RE.search(segment) or _PASS_FLIPFLOP_RE.search(segment):
      return "INDETERMINATE"
    if _QUALIFIED_PASS_RE.search(segment):
      return "FAIL"
    for fm in _FAIL_WORD_RE.finditer(segment):
      if not _NEGATED_FAIL_PREFIX_RE.search(segment[: fm.start()]):
        return "FAIL"
    for pm in _PASS_WORD_RE.finditer(segment):
      if _NEGATED_PASS_PREFIX_RE.search(segment[: pm.start()]):
        return "FAIL"
    return "PASS"

  found_verdicts: list[str] = []
  last_verdict_idx = -1
  for idx, ln in enumerate(lines):
    match = VERDICT_LINE_RE.match(ln)
    if not match:
      continue
    last_verdict_idx = idx
    rhs = match.group(1).strip()
    token_match = _VERDICT_TOKEN_RE.match(rhs)
    if not token_match:
      return "indeterminate"
    token = token_match.group(1).upper()
    tail = token_match.group(2).strip().lstrip("*_` \t").rstrip("*_` \t")
    if tail:
      if _AMBIGUOUS_TAIL_RE.search(tail):
        return "indeterminate"
      if token == "PASS":
        outcome = _pass_tail_indicates_failure(tail)
        if outcome == "INDETERMINATE":
          return "indeterminate"
        token = outcome
      else:
        for pm in _PASS_WORD_RE.finditer(tail):
          if not _NEGATED_PASS_PREFIX_RE.search(tail[: pm.start()]):
            return "indeterminate"
    found_verdicts.append(token)

  if found_verdicts:
    unique = set(found_verdicts)
    if len(unique) != 1:
      return "indeterminate"
    final_tok = next(iter(unique))
    if final_tok == "PASS" and last_verdict_idx >= 0:
      trailing = "\n".join(
          ln.strip() for ln in lines[last_verdict_idx + 1 :] if ln.strip()
      )
      if trailing:
        post_outcome = _pass_tail_indicates_failure(trailing)
        if post_outcome == "INDETERMINATE":
          return "indeterminate"
        final_tok = post_outcome
    return "pass" if final_tok == "PASS" else "fail"

  bare = "\n".join(lines).strip().strip("*_`#- \t").upper()
  if bare == "PASS":
    return "pass"
  if bare == "FAIL":
    return "fail"
  return "indeterminate"


def parse_verifier_verdict(text: str) -> bool:
  """Returns `True` only when the Blind Verifier explicitly certified `PASS`."""
  return parse_verifier_verdict_status(text) == "pass"


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  """Extracts non-null extra fields from a streamed SDK object `part`.

  The OpenAI SDK stores undeclared provider fields in `part.model_extra`.

  Args:
    part: Streamed Pydantic model object (delta, tool call, or function).
    known: Set of standard field names to exclude.

  Returns:
    Dictionary of extra fields not in `known` whose values are not `None`.
  """
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def merged(old: Any, new: Any, key: str = "") -> Any:
  """Merges a single delta's extra field value `new` into `old`.

  Merges dictionaries key-by-key, concatenates lists, and replaces scalars.
  Delegates `thinking_blocks` lists to `thinking_blocks()`.

  Args:
    old: Accumulated field value so far.
    new: Incoming delta field value.
    key: Field name being merged.

  Returns:
    The merged field value.
  """
  if key == "thinking_blocks" and isinstance(new, list):
    return thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  """Accumulates streamed Claude `thinking_blocks` deltas.

  Joins consecutive deltas into the current block until a `signature` closes it;
  redacted blocks (containing `data`) arrive whole and are kept separate.

  Args:
    blocks: Existing list of accumulated thinking blocks.
    new: New list of thinking block deltas from the stream chunk.

  Returns:
    Updated list of thinking block dictionaries.
  """
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def signed(block: Any) -> bool:
  """Returns whether `block` has a `signature` or redacted `data` field.

  Args:
    block: Candidate thinking block dictionary.

  Returns:
    `True` if Claude will accept `block` in a subsequent turn, else `False`.
  """
  return isinstance(block, dict) and bool(
      block.get("signature") or block.get("data")
  )


def drop_thinking(
    message: dict[str, Any], unless: Any = lambda block: False
) -> dict[str, Any]:
  """Filters `thinking_blocks` in `message`, keeping blocks matching `unless`.

  Args:
    message: Assistant message dictionary to modify in place.
    unless: Predicate `unless(block)` returning `True` for blocks to keep.

  Returns:
    The modified `message` dictionary.
  """
  if isinstance(message.get("thinking_blocks"), list):
    message["thinking_blocks"] = [
        b for b in message["thinking_blocks"] if unless(b)
    ]
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(
      fields.get("thinking_blocks"), list
  ):
    message["provider_specific_fields"] = {
        **fields,
        "thinking_blocks": [b for b in fields["thinking_blocks"] if unless(b)],
    }
  return message


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Returns the messages a Chat Completions call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control` (2 of Claude's 4 cache breakpoints), so every turn reads the
  conversation so far from the cache instead of paying for all of it again.
  The stored conversation stays as it is.

  Args:
    messages: The conversation so far.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Converts Chat Completions messages into Responses API input items.

  Assistant turns produced by the Responses API are replayed using their saved
  output items (including encrypted reasoning). Each function call takes its id
  and name from the turn's stored tool call, and its arguments as
  `parse_arguments` rewrote them.

  Args:
    messages: Conversation messages in Chat Completions format.

  Returns:
    The `input` list for a Responses API call.
  """
  items = []
  for m in messages:
    if m["role"] == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": m["tool_call_id"],
          "output": m["content"],
      })
    elif m["role"] != "assistant":
      items.append({"role": m["role"], "content": m["content"]})
    elif "output_items" in m:
      calls = iter(m.get("tool_calls") or [])
      for item in m["output_items"]:
        call = None
        if item.get("type") == "function_call":
          call = next(calls, None)
        if call:
          item = {
              **item,
              "call_id": call["id"],
              "name": call["function"]["name"],
              "arguments": call["function"]["arguments"],
          }
        items.append(item)
    else:
      if m.get("content"):
        items.append({"role": "assistant", "content": m["content"]})
      items += [
          {
              "type": "function_call",
              "call_id": c["id"],
              "name": c["function"]["name"],
              "arguments": c["function"]["arguments"],
          }
          for c in m.get("tool_calls") or []
      ]
  return items


def chat_usage(usage: Any) -> Any:
  """Returns Responses API `usage` in the shape `record` and `report` read.

  Args:
    usage: A Responses API usage object, or None.

  Returns:
    An object with `prompt_tokens`, `completion_tokens` and
    `prompt_tokens_details.cached_tokens`, as Chat Completions reports them, or
    None.
  """
  if usage is None:
    return None
  details = getattr(usage, "input_tokens_details", None)
  return types.SimpleNamespace(
      prompt_tokens=usage.input_tokens or 0,
      completion_tokens=usage.output_tokens or 0,
      prompt_tokens_details=types.SimpleNamespace(
          cached_tokens=getattr(details, "cached_tokens", 0) or 0
      ),
  )


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server and its discovered tools."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"], client="ple-council-hybrid")
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    """Initializes the MCP session and fetches the server's tool list."""
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    """Calls tool `name` on the MCP server and formats the result as text.

    Args:
      name: Unprefixed MCP tool name on this server.
      arguments: Tool input arguments dictionary.

    Returns:
      Formatted text output (prefixed with `error: ` if `isError` is set).
    """
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:TOOL_RESULT_CHARS])
      elif kind == "resource_link":  # its uri, name and mimeType
        parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class Reply:
  """Accumulates a streamed chat-completion response and its tool calls."""

  def __init__(self):
    self.text, self.reasoning, self.calls, self.usage, self.finish = (
        "",
        "",
        {},
        None,
        None,
    )
    self.extra = {}  # fields beyond DELTA_FIELDS, sent back with the message
    self._by_index, self._by_id, self._last = {}, {}, None

  def add_call(self, part: Any) -> None:
    """Adds one streamed tool-call delta to the accumulated calls.

    Groups deltas by `index`, or by `id` when an endpoint omits or reuses
    `index`. Deltas with neither continue the most recent call unless
    `_another_call` detects a new call boundary. Preserves provider-specific
    extra fields on both the call and its `function`.

    Args:
      part: Streamed tool-call delta object from a completion chunk.
    """
    index, call_id = (
        getattr(part, "index", None),
        getattr(part, "id", None) or "",
    )
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    key = self._by_index.get(index) if index is not None else None
    if (
        key is not None
        and call_id
        and self.calls[key]["id"] not in ("", call_id)
    ):
      key = None
    if (
        key is not None
        and not call_id
        and name
        and self._another_call(self.calls[key], name)
    ):
      key = None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._another_call(self.calls[self._last], name))
    ):
      key = self._last
    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (
        (getattr(function, "arguments", None) or "") if function else ""
    )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _another_call(call: dict[str, Any], name: str) -> bool:
    """Checks whether a nameless-ID delta for `name` starts a new tool call.

    Returns `True` when `call` already has a function name and either `name`
    differs or `call["arguments"]` is already a complete JSON object.

    Args:
      call: Currently accumulating tool-call dictionary.
      name: Function name on the incoming delta.

    Returns:
      `True` if the delta begins a separate tool call, else `False`.
    """
    if not call["name"]:
      return False
    if name != call["name"]:
      return True
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self) -> dict[str, Any]:
    """Builds the assistant message dict for the conversation history.

    Preserves provider-specific fields while stripping unsigned thinking blocks
    that Claude would reject.

    Returns:
      The formatted assistant message dictionary.
    """
    message = {**self.extra, "role": "assistant", "content": self.text or None}
    if self.calls:
      message["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      message["reasoning_content"] = self.reasoning
    return drop_thinking(message, unless=signed)


class OutOfTime(Exception):  # pylint: disable=g-bad-exception-name
  """Raised when retrying a failed model call would exceed the time budget."""


class CutOff(asyncio.TimeoutError):  # pylint: disable=g-bad-exception-name
  """Raised when a streamed reply is cut off by its per-call deadline."""


class StreamBadRequest(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream reports a non-retryable bad request error.

  OpenAI streams report errors via `type` and `code` strings (such as
  `invalid_request_error` or `context_length_exceeded`) instead of an HTTP 400
  status. Treating them as 400-equivalent allows `remedy()` to adjust the
  request rather than retrying it unchanged.
  """


# `type` or `code` values of an in-stream error that mark a bad request
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})


def stream_error(error: Any) -> openai.OpenAIError:
  """Classifies an in-stream error object as a bad request or a truncated stream.

  Args:
    error: Error object or dict reported inside an SSE stream.

  Returns:
    `StreamBadRequest` if the error type, code, or message indicates an invalid
    request or context overflow; otherwise `StreamCut` so the call is retried.
  """

  def field(name: str) -> Any:
    if isinstance(error, dict):
      return error.get(name)
    return getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"the stream reported an error: {message}")


class StreamCut(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream ends before reporting a finish reason.

  Indicates a dropped connection, proxy timeout, or transient in-stream error.
  The partial response is discarded and the call is retried.
  """


class Agent:
  """Manages conversation, guarded tool execution, and compaction loop."""

  def __init__(
      self,
      session: taskbridge.Session,
      guard_state: engineering_guard.GuardState | None = None,
      *,
      read_only: bool = False,
      shared_mcp: dict[str, tuple[MCPServer, dict[str, Any]]] | None = None,
  ):
    self.session = session
    self.read_only = read_only
    self.guard_state = guard_state or engineering_guard.GuardState(
        session_id=str(session.task.get("session") or "default"),
        workdir=session.workdir,
    )
    self._finalist_enabled = bool(
        not read_only
        and ENABLE_FINALIST_CHECK
        and finalist_search.is_constrained_optimization_task(
            getattr(session, "instruction", "")
        )
    )
    if read_only:
      self.tools = [
          t for t in TOOLS if t["function"]["name"] in ("bash", "read_file")
      ] + [
          t
          for t in engineering_guard.GUARD_TOOL_SPECS
          if t["function"]["name"] == "audit_deliverables"
      ]
    else:
      self.tools = list(TOOLS) + list(engineering_guard.GUARD_TOOL_SPECS)
      if self._finalist_enabled:
        self.tools += list(finalist_search.FINALIST_TOOL_SPECS)
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self._shared_mcp = shared_mcp
    self.messages: list[dict[str, Any]] = []
    self.prompt_tokens = 0
    self.tool_turns = 0
    self.written_files: set[str] = set()
    self._read_sem = asyncio.Semaphore(READ_ONLY_CONCURRENCY)
    # Each call asks for output_limit(): output_ceiling (MAX_OUTPUT_TOKENS,
    # lowered by shrink_output when the endpoint refuses that many), or less
    # when the context window has less room beside the prompt.
    self.output_ceiling = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
    self.context_window: int | None = None  # learned from a context-full error
    self.max_output = self.output_ceiling  # the limit the last call asked for
    # max_tokens once an endpoint refuses this one
    self.token_limit = "max_completion_tokens"
    # empty once an endpoint refuses it
    self.effort = {"reasoning_effort": EFFORT}
    # whether calls go to the Responses API rather than Chat Completions
    self.responses = MODEL.lower().startswith(RESPONSES_MODELS)
    self.finish_margin = FINISH_MARGIN_SEC

  def inherit_transport(self, other: Agent) -> None:
    """Copies learned endpoint transport adaptations from `other`."""
    self.output_ceiling = other.output_ceiling
    self.context_window = other.context_window
    self.token_limit = other.token_limit
    self.effort = dict(other.effort)
    self.responses = other.responses

  def _init_finish_margin(self) -> float | None:
    """Computes `self.finish_margin` from remaining session time."""
    left = self.session.time_left()
    self.finish_margin = (
        FINISH_MARGIN_SEC
        if left is None
        else min(FINISH_MARGIN_SEC, max(left, 0) / 4)
    )
    return left

  def append_user(self, content: str) -> None:
    """Appends a user turn, merging if the previous message is also `user`."""
    if self.messages and self.messages[-1]["role"] == "user":
      self.messages[-1] = {
          **self.messages[-1],
          "content": f"{self.messages[-1]['content']}\n\n{content}",
      }
    else:
      self.messages.append({"role": "user", "content": content})

  async def run(self, max_turns: int | None = None) -> str:
    """Runs the primary worker loop until the initial deliverable answer."""
    mcp = await self.connect_mcp()
    left = self._init_finish_margin()
    sys_prompt = SYSTEM.format(
        workdir=self.session.workdir,
        mcp=mcp,
        minutes=int(left / 60) if left else "unlimited",
    )
    if self._finalist_enabled:
      sys_prompt += finalist_search.FINALIST_SYSTEM_ADDENDUM
    self.messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": self.session.instruction},
    ]
    return await self._loop(max_turns=max_turns, update_final=True)

  async def continue_with_prompt(
      self,
      prompt: str,
      max_turns: int | None = None,
      update_final: bool = False,
  ) -> str:
    """Continues the existing conversation with a bounded staged repair prompt."""
    self.append_user(prompt)
    return await self._loop(max_turns=max_turns, update_final=update_final)

  async def run_verifier(
      self, prompt: str, max_turns: int | None = None
  ) -> str:
    """Runs a fresh-context read-only Blind Verifier session."""
    mcp = await self.connect_mcp()
    self._init_finish_margin()
    self.messages = [
        {
            "role": "system",
            "content": VERIFIER_SYSTEM.format(
                workdir=self.session.workdir,
                mcp=mcp,
            ),
        },
        {"role": "user", "content": prompt},
    ]
    return await self._loop(max_turns=max_turns, update_final=False)

  async def _loop(
      self, max_turns: int | None = None, update_final: bool = True
  ) -> str:
    """Executes the model/tool turn loop until completion or budget limit."""
    nudges, head, turns_in_loop = 0, "", 0
    while True:
      left = self.session.time_left()
      if left is not None and left < self.finish_margin:
        return await self.finish("Time is almost up.", update_final=update_final)
      if max_turns is not None and turns_in_loop >= max_turns:
        return await self.finish(
            "Step budget for this pass is reached.", update_final=update_final
        )
      try:
        reply = await self.complete(head=head if update_final else None)
      except OutOfTime:
        return await self.finish(
            "Time is almost up, and the model is not answering.",
            update_final=update_final,
        )
      # what it streamed is the answer if the summary call fails too
      except CutOff:
        return await self.finish("Time is almost up.", update_final=update_final)
      arguments = [parse_arguments(call) for call in reply.calls.values()]
      if reply.text or reply.calls:
        # A turn with neither (its output went to hidden reasoning, or a content
        # filter stopped it) is not sent back: endpoints refuse an assistant
        # message with null content and no tool calls.
        self.messages.append(reply.message())
      text = visible(head + reply.text)
      if update_final and text:
        self.session.final_message = text
      if not reply.calls:
        if visible(reply.text) and reply.finish == "length":
          # cut off at the output limit: ask for the rest, and reset the
          # empty-turn count
          nudges, head = 0, head + reply.text
          self.messages.append({
              "role": "user",
              "content": (
                  f"Your reply was cut off at the {self.max_output}-token"
                  " output limit. Continue where it stopped, and put long"
                  " content in files with write_file rather than in a reply."
              ),
          })
          continue
        if visible(reply.text) or nudges >= 2:
          return text or (self.session.final_message if update_final else "")
        nudges += 1  # only consecutive empty turns end the run
        self.messages.append({
            "role": "user",
            "content": (
                "Continue the task; when it is done, answer with "
                "your summary of the deliverables."
                if not self.read_only
                else "Finish your verification and end with VERDICT: PASS or VERDICT: FAIL."
            ),
        })
        continue
      nudges, head = 0, ""
      turns_in_loop += 1
      self.tool_turns += 1
      await self.execute_tool_calls(reply, arguments)
      left = self.session.time_left()
      if left is not None:
        self.messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]"
      if self.prompt_tokens > self.compact_at():
        await self.compact()

  def is_read_only_call(self, name: str, args: dict[str, Any] | str) -> bool:
    """Returns whether a tool call is strictly read-only and safe to batch."""
    if not isinstance(args, dict):
      return False
    if name in ("read_file", "mcp_find", "audit_deliverables"):
      return True
    target = name
    if name == "mcp_call":
      target = str(args.get("tool", ""))
    if target in self.mcp:
      _, t = self.mcp[target]
      return (
          engineering_guard.classify_mcp_mutability(
              t["name"], t.get("description") or ""
          )
          == "read_only"
      )
    return False

  async def execute_tool_calls(
      self, reply: Reply, arguments: list[dict[str, Any] | str]
  ) -> None:
    """Executes tool calls, batching contiguous read-only calls in parallel.

    Contiguous read-only calls (`read_file`, `mcp_find`, `audit_deliverables`,
    and MCP tools classified as `read_only`) run concurrently under
    `self._read_sem` (`Semaphore(6)`). All mutating tools (`bash`,
    `write_file`, `edit_file`, `ledger_upsert`, `snapshot_incumbent`, and
    mutating/irreversible MCP tools) run strictly sequentially in emission
    order.
    """
    items = list(zip(reply.calls.values(), arguments, strict=True))

    async def _run_one(
        call: dict[str, Any], args: dict[str, Any] | str, gated: bool
    ) -> str:
      if not isinstance(args, dict):
        result = args
      elif gated:
        async with self._read_sem:
          result = await self.run_tool(call["name"], args)
      else:
        result = await self.run_tool(call["name"], args)
      if reply.finish == "length" and isinstance(args, str):
        result += (
            f" Your reply hit the {self.max_output}-token output limit; write"
            " large files in parts."
        )
      return result

    idx = 0
    while idx < len(items):
      call, args = items[idx]
      if self.is_read_only_call(call["name"], args):
        end = idx + 1
        while end < len(items) and self.is_read_only_call(
            items[end][0]["name"], items[end][1]
        ):
          end += 1
        batch = items[idx:end]
        if len(batch) > 1:
          results = await asyncio.gather(
              *(_run_one(c, a, gated=True) for c, a in batch)
          )
        else:
          results = [await _run_one(call, args, gated=True)]
        for (c, _), res in zip(batch, results, strict=True):
          self.messages.append(
              {"role": "tool", "tool_call_id": c["id"], "content": res}
          )
        idx = end
      else:
        res = await _run_one(call, args, gated=False)
        self.messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": res}
        )
        idx += 1

  async def finish(self, why: str, update_final: bool = True) -> str:
    """Prompts the model for a final summary without tools when time is up.

    Args:
      why: Reason string prepended to the wrap-up prompt.
      update_final: Whether to update/fallback to `self.session.final_message`.

    Returns:
      The final summary text, falling back to `self.session.final_message` when
      `update_final` is True.
    """
    prompt = (
        f"{why} Stop working now and answer with your final "
        "summary: what you delivered, where, and the key results."
        if not self.read_only
        else (
            f"{why} Stop inspecting now and emit your final line "
            "(VERDICT: PASS or VERDICT: FAIL with defects)."
        )
    )
    self.append_user(prompt)
    left = self.session.time_left()
    # the summary call gets taskbridge.time_share(left, 30) seconds, and at
    # least 5
    reserve = (
        0 if left is None else left - max(5, taskbridge.time_share(left, 30))
    )
    try:
      text = visible(
          (
              await self.complete(
                  tool_choice="none",
                  reserve=reserve,
                  head="" if update_final else None,
              )
          ).text
      )
    except (CutOff, openai.OpenAIError, OutOfTime):
      text = ""
    if update_final:
      if text:
        self.session.final_message = text
      return text or self.session.final_message
    return text

  async def connect_mcp(self) -> str:
    """Connects to the task's MCP servers (or reuses `shared_mcp`).

    Exposes a small set of MCP tools directly as OpenAI functions; for larger
    tool sets, lists their names in the system prompt and exposes `mcp_find`
    and `mcp_call`. When `self.read_only` is True, only read-only MCP tools are
    exposed.

    Returns:
      The system-prompt section describing the available MCP tools.
    """
    if self._shared_mcp is not None:
      for name, (server, t) in self._shared_mcp.items():
        if self.read_only:
          mutability = engineering_guard.classify_mcp_mutability(
              t["name"], t.get("description") or ""
          )
          if mutability != "read_only":
            continue
        self.mcp[name] = (server, t)
    else:
      for spec in self.session.mcp_servers:
        server = MCPServer(self.session, spec)
        try:
          await server.start()
        except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
          await self.session.log(f"MCP server {server.name} unavailable: {exc}")
          continue
        for t in server.tools:
          if self.read_only:
            mutability = engineering_guard.classify_mcp_mutability(
                t["name"], t.get("description") or ""
            )
            if mutability != "read_only":
              continue
          name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
          self.mcp[unique_name(name, self.mcp)] = (server, t)
        await self.session.log(
            f"MCP server {server.name}: {len(server.tools)} tools"
        )
    if not self.mcp:
      return ""
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(self.tools) + len(functions) <= MAX_TOOLS
    ):
      self.tools += functions
      return MCP_DIRECT
    self.tools += MCP_TOOLS
    servers: dict[str, list[str]] = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
    return MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )

  def find_mcp(self, query: str) -> str:
    """Finds MCP tools matching `query` and formats their schemas.

    Returns as many matching tool schemas as fit within `TOOL_RESULT_CHARS`
    (always at least one, without truncating any individual schema).

    Args:
      query: Tool name or search keywords.

    Returns:
      Formatted descriptions and JSON parameter schemas of matching tools.
    """
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return (
          f"no tool matches {query!r}; the names are listed in the system"
          " prompt"
      )
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
        f" {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  async def complete(
      self,
      tool_choice: str = "auto",
      reserve: float | None = None,
      head: str | None = None,
  ) -> Reply:
    """Streams one model completion with retries and context-limit recovery.

    Stops streaming `reserve` seconds before the task deadline. Automatically
    adapts token limit parameters, shrinks output ceilings, or compacts the
    conversation when the endpoint reports a context-length error.

    Args:
      tool_choice: OpenAI `tool_choice` value (`"auto"` or `"none"`).
      reserve: Seconds before the task deadline at which to cut off the call.
      head: Prefix text from a prior length-truncated reply, if continuing.

    Returns:
      The completed `Reply` object.

    Raises:
      OutOfTime: If a transient error occurs and there is not enough time left
        to wait and retry.
      CutOff: If the response is still streaming when `reserve` is reached.
      openai.APIError: If a non-retryable API error occurs or retries are
        exhausted.
      StreamCut: If every stream, retries included, ends without a finish
        reason.
    """
    reserve = self.finish_margin if reserve is None else reserve
    waits = iter(RETRY_WAITS)
    while True:
      try:
        reply = await self.stream(self.messages, tool_choice, reserve, head)
        if reply.finish is None:
          raise StreamCut("the stream ended without a finish reason")
        await self.record(reply)
        return reply
      except openai.APIStatusError as exc:
        if exc.status_code == 400 and await self.remedy(str(exc)):
          continue
        if not (exc.status_code in (408, 409, 429) or exc.status_code >= 500):
          raise
        failure = exc
      except StreamBadRequest as exc:
        if await self.remedy(str(exc)):
          continue
        raise
      # a connection error, a timeout, or a stream that errored or ended early
      except (openai.APIError, StreamCut) as exc:
        failure = exc
      wait = next(waits, None)
      if wait is None:
        raise failure
      left = self.session.time_left()
      if left is not None and left - wait < reserve:
        await self.session.log(
            f"model call failed ({str(failure)[:300]}); no time left to wait"
            f" {wait}s"
        )
        raise OutOfTime(str(failure)[:300]) from failure
      await self.session.log(
          f"model call failed ({str(failure)[:300]}); again in {wait}s"
      )
      await asyncio.sleep(wait)

  async def remedy(self, error: str) -> bool:
    """Adjusts request parameters for the next call after a bad request.

    Args:
      error: The error message returned by a 400 response or stream failure.

    Returns:
      True if the request parameters were adjusted and the call can be retried.
    """
    if CONTEXT_FULL.search(error):
      sent, measured = self.max_output, self.learn_context(error)
      if (
          measured
          and self.room() >= MIN_OUTPUT
          and self.output_limit() < sent
      ):
        return True
      return bool(
          await self.compact(force=True)
          or (not measured and self.output_limit() < sent)
          or self.cut_unread()
      )
    return (
        self.use_responses(error)
        or self.use_max_tokens(error)
        or self.drop_effort(error)
        or self.shrink_output(error)
    )

  def use_responses(self, error: str) -> bool:
    """Switches to the Responses API if a Chat Completions 400 points there."""
    if self.responses or not RESPONSES_ONLY.search(error):
      return False
    self.responses = True
    return True

  def use_max_tokens(self, error: str) -> bool:
    """Switches to `max_tokens` if `error` rejects `max_completion_tokens`."""
    if (
        self.token_limit != "max_completion_tokens"
        or "max_completion_tokens" not in error
        or not UNSUPPORTED.search(error)
    ):
      return False
    self.token_limit = "max_tokens"
    return True

  def drop_effort(self, error: str) -> bool:
    """Stops sending `reasoning_effort` once an endpoint refuses it."""
    if not self.effort or not re.search(r"reasoning[._]effort", error):
      return False
    self.effort = {}
    return True

  def shrink_output(self, error: str) -> bool:
    """Lowers `output_ceiling` when `error` indicates a smaller output limit."""
    if UNSUPPORTED.search(error):
      return False
    limit = re.search(r"(\d+)\s*\(exclusive\)", error)
    stated = re.search(
        r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
        r" )?(?:number of )?(?:output|"
        r"completion) tokens (?:is |of )?(\d+)",
        error,
        re.IGNORECASE,
    )
    if limit:
      new = int(limit.group(1)) - 1
    elif stated:
      new = int(next(g for g in stated.groups() if g))
    elif re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.IGNORECASE
    ):
      new = self.max_output // 2
    else:
      return False
    if new >= self.max_output or new < MIN_OUTPUT:
      return False
    self.output_ceiling = new
    return True

  def learn_context(self, error: str) -> bool:
    """Extracts context window and prompt token counts from `error`."""
    window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
    if window:
      self.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.context_window)

  def room(self) -> int | None:
    """Returns remaining output token capacity in the known context window."""
    return (
        self.context_window - self.prompt_tokens - CONTEXT_MARGIN
        if self.context_window
        else None
    )

  def output_limit(self) -> int:
    """Computes the max output tokens to request on the next completion call."""
    room = self.room()
    return (
        self.output_ceiling
        if room is None
        else max(MIN_OUTPUT, min(self.output_ceiling, room))
    )

  def compact_at(self) -> int:
    """Returns the prompt token threshold at which to trigger compaction."""
    if not self.context_window:
      return COMPACT_AT_TOKENS
    room = min(self.output_ceiling, self.context_window // 2)
    return max(
        self.context_window // 4,
        min(COMPACT_AT_TOKENS, self.context_window - room - CONTEXT_MARGIN),
    )

  def estimate_prompt_tokens(self) -> int:
    """Estimates prompt token count at four JSON characters per token."""
    return (
        sum(
            len(json.dumps({k: v for k, v in m.items() if k != "output_items"}))
            for m in self.messages
        )
        // 4
    )

  async def stream(
      self,
      messages: list[dict[str, Any]],
      tool_choice: str,
      reserve: float,
      head: str | None = None,
  ) -> Reply:
    """Streams a single chat completion call up to `reserve` seconds before end."""
    left = self.session.time_left()
    self.max_output = self.output_limit()
    reply = Reply()

    async def read():
      if self.responses:
        await self.respond(reply, messages, tool_choice)
        return
      stream = await client.chat.completions.create(
          model=MODEL,
          messages=marked(messages),
          tools=self.tools,
          tool_choice=tool_choice,
          stream=True,
          stream_options={"include_usage": True},
          **self.effort,
          **{self.token_limit: self.max_output},
      )
      async for chunk in stream:
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        delta = chunk.choices[0].delta
        reply.finish = chunk.choices[0].finish_reason or reply.finish
        reply.text += delta.content or ""
        reply.reasoning += (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
        for part in delta.tool_calls or []:
          reply.add_call(part)

    try:
      await asyncio.wait_for(read(), None if left is None else left - reserve)
    except (TimeoutError, asyncio.CancelledError) as exc:
      if head is not None:
        self.session.final_message = (
            visible(head + reply.text) or self.session.final_message
        )
      if isinstance(exc, asyncio.CancelledError):
        raise
      raise CutOff() from None
    except openai.APIError as exc:
      # the SDK raises an error sent inside a chat stream as an APIError
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          stream_error(said), StreamCut
      ):
        raise
      raise StreamBadRequest(said["message"]) from exc
    for n, call in reply.calls.items():
      call["id"] = call["id"] or f"call_{n}_{len(self.messages)}"
      # some open models leak chat-template tokens into it
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def respond(
      self, reply: Reply, messages: list[dict[str, Any]], tool_choice: str
  ) -> None:
    """Streams a single Responses API call into `reply`."""
    effort = self.effort.get("reasoning_effort")
    stream = await client.responses.create(
        model=MODEL,
        input=response_input(messages),
        tools=[
            {"type": "function", **t["function"], "strict": False}
            for t in self.tools
        ],
        tool_choice=tool_choice,
        stream=True,
        store=False,
        include=["reasoning.encrypted_content"],
        max_output_tokens=self.max_output,
        **({"reasoning": {"effort": effort}} if effort else {}),
    )
    async for event in stream:
      kind = getattr(event, "type", "")
      if kind == "response.output_text.delta":
        reply.text += event.delta or ""
      elif kind in ("error", "response.failed"):
        raise stream_error(
            getattr(getattr(event, "response", None), "error", None) or event
        )
      elif kind in ("response.completed", "response.incomplete"):
        done = event.response
        items = [i.model_dump(exclude_none=True) for i in done.output or []]
        reply.extra = {"output_items": items}
        reply.text = "".join(
            part.get("text", "")
            for item in items
            if item.get("type") == "message"
            for part in item.get("content") or []
            if part.get("type") == "output_text"
        )
        for item in items:
          if item.get("type") == "function_call":
            reply.calls[len(reply.calls)] = {
                "id": item.get("call_id") or "",
                "name": item.get("name") or "",
                "arguments": item.get("arguments") or "",
                "extra": {},
                "function_extra": {},
            }
        reply.usage = chat_usage(done.usage)
        reason = getattr(done.incomplete_details, "reason", None)
        if kind == "response.completed":
          reply.finish = "tool_calls" if reply.calls else "stop"
        else:
          reply.finish = reason if reason == "content_filter" else "length"

  async def record(self, reply: Reply) -> None:
    """Updates `prompt_tokens` from `reply` and reports token usage."""
    if reply.usage is None:
      self.prompt_tokens = self.estimate_prompt_tokens()
      return
    self.prompt_tokens = reply.usage.prompt_tokens or 0
    await self.report(reply)

  async def report(self, reply: Reply) -> None:
    """Reports token usage from `reply` to the evaluator session if present."""
    usage = reply.usage
    if usage is None:
      return
    cached = (
        getattr(
            getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
        )
        or 0
    )
    await self.session.usage(
        MODEL, usage.prompt_tokens or 0, usage.completion_tokens or 0, cached
    )

  async def run_tool(self, name: str, args: dict[str, Any]) -> str:
    """Dispatches a tool call by `name` and returns its clipped text output."""
    role = "verifier:" if self.read_only else ""
    await self.session.log(f"{role}{name} {json.dumps(args)[:400]}")
    try:
      if engineering_guard.is_guard_tool(name):
        if self.read_only and name != "audit_deliverables":
          return f"error: verifier is read-only; cannot call {name}"
        return clip(
            await engineering_guard.handle_guard_tool(
                self.session, self.guard_state, name, args
            )
        )
      if self._finalist_enabled and finalist_search.is_finalist_tool(name):
        if self.read_only:
          return f"error: verifier is read-only; cannot call {name}"
        return clip(
            await finalist_search.handle_finalist_tool(
                self.session, self.guard_state, args
            )
        )
      if name == "mcp_call":
        name, args = str(args.get("tool", "")), args.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        if not isinstance(args, dict):
          return "error: mcp_call arguments must be a JSON object"
        if name not in self.mcp:
          return f"error: no tool named {name!r}; use mcp_find"
      if name in self.mcp:
        server, t = self.mcp[name]
        mutability = engineering_guard.classify_mcp_mutability(
            t["name"], t.get("description") or ""
        )
        if self.read_only and mutability != "read_only":
          return (
              f"error: verifier is read-only; cannot call {mutability} MCP"
              f" tool {name!r}"
          )
        if mutability == "irreversible":
          self.guard_state.irreversible_mcp_calls.append(name)
          await self.session.log(
              f"[guard] irreversible MCP call: {name}"
              f" {json.dumps(args)[:300]}"
          )
        return clip(await server.call(t["name"], args))
      if name == "mcp_find":
        return self.find_mcp(str(args.get("query", "")))
      if self.read_only and name in ("write_file", "edit_file"):
        return f"error: verifier is read-only; cannot call {name}"
      handler = {
          "bash": self.bash,
          "read_file": self.read_file,
          "write_file": self.write_file,
          "edit_file": self.edit_file,
      }.get(name)
      return (
          clip(await handler(**args))
          if handler
          else f"error: there is no tool named {name}"
      )
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  def path(self, path: str) -> str:
    """Resolves `path` relative to `self.session.workdir` if not absolute."""
    return (
        path
        if path.startswith("/")
        else posixpath.join(self.session.workdir, path)
    )

  async def bash(self, command: str, timeout_sec: int = 120) -> str:
    """Executes `command` with bash in the task container."""
    cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    left = self.session.time_left()
    if left is not None:
      cap = min(cap, max(1, int(left - self.finish_margin)))
    result = await self.session.exec(
        command, taskbridge.positive_int(timeout_sec, 120, cap)
    )
    note = " (timed out)" if result.get("timed_out") else ""
    return (
        "exit code"
        f" {result['exit_code']}{note}\n{result['output'] or '(no output)'}"
    )

  async def read_file(self, path: str) -> str:
    """Reads a UTF-8 text file from `path` in the task container."""
    data = await self.session.read_file(self.path(path))
    if b"\0" in data[:8192]:
      return (
          f"{path} is a binary file ({len(data)} bytes); inspect it with bash"
          " (python3, unzip -l, ...)"
      )
    return data.decode("utf-8", "replace") or "(empty file)"

  async def write_file(
      self, path: str, content: str, append: bool = False
  ) -> str:
    """Writes or appends `content` to `path` in the task container."""
    resolved = self.path(path)
    size = await self.session.write_file(
        resolved, content, append=bool(append)
    )
    self.written_files.add(resolved)
    return f"{path} now holds {size} bytes"

  async def edit_file(
      self, path: str, old_text: str, new_text: str, replace_all: bool = False
  ) -> str:
    """Replaces `old_text` with `new_text` in `path` inside the task container."""
    resolved = self.path(path)
    text = (await self.session.read_file(resolved)).decode("utf-8")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {path}"
    if count > 1 and not replace_all:
      return (
          f"error: old_text occurs {count} times in {path}; add context to make"
          " it unique, or set replace_all"
      )
    await self.session.write_file(
        resolved,
        text.replace(old_text, new_text, -1 if replace_all else 1),
    )
    self.written_files.add(resolved)
    return f"replaced {count if replace_all else 1} occurrence(s) in {path}"

  def unread(self) -> list[dict[str, Any]]:
    """Returns tool result messages appended after the last assistant turn."""
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  async def compact(self, force: bool = False) -> bool:
    """Compacts conversation history while preserving pinned ledger state.

    First truncates older read tool outputs (keeping `KEEP_RECENT_RESULTS`
    unless `force` is `True`). If that is insufficient, summarizes older turns
    via a model call and appends `render_ledger_anchor(self.guard_state)` to
    the injected summary message so hard constraints, units, bounds, and
    deliverable paths survive compaction verbatim.
    """
    unread = {id(m) for m in self.unread()}
    results = [
        (n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"
    ]
    cuts, size = [], max(
        self.estimate_prompt_tokens(), self.prompt_tokens if force else 0
    )
    for n, m in results if force else results[:-KEEP_RECENT_RESULTS]:
      if force and self.context_window and size <= self.compact_at():
        break
      if len(m["content"]) > 600 and id(m) not in unread:
        size -= (len(m["content"]) - 400) // 4
        m["content"] = (
            m["content"][:400]
            + "\n[... removed to save context; run the tool again if needed"
            " ...]"
        )
        cuts.append(n)
    if cuts:
      await self.session.log(f"context: cut {len(cuts)} old tool results")
      self.prompt_tokens = self.estimate_prompt_tokens()
      if (
          not force
          or not self.context_window
          or self.prompt_tokens <= self.compact_at()
      ):
        return True
    cut = len(self.messages) - 6
    # the kept turns must not start with tool results whose call was replaced by
    # the notes
    while cut > 3 and self.messages[cut]["role"] == "tool":
      cut -= 1
    if cut < 10:  # too few turns to be worth a notes call
      return bool(cuts)
    try:
      notes = await self.stream(
          self.messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
          "none",
          self.finish_margin,
      )
    except (TimeoutError, openai.APIError, StreamCut) as exc:
      await self.session.log(
          f"context: notes failed ({str(exc)[:200] or 'out of time'})"
      )
      return bool(cuts)
    await self.report(notes)
    if notes.finish is None:
      await self.session.log(
          "context: the notes were cut short, so the turns are kept"
      )
      return bool(cuts)
    text = visible(notes.text)
    if not text:
      await self.session.log(
          "context: the notes came back empty, so the turns are kept"
      )
      return bool(cuts)
    if notes.finish == "length":
      text += "\n[the notes were cut off at the output limit]"
    summary_content = (
        "Your notes on the work so far (earlier "
        "turns were removed to save context):\n"
        + text
    )
    anchor = engineering_guard.render_ledger_anchor(self.guard_state)
    if anchor:
      summary_content += "\n\n" + anchor
    self.messages = (
        self.messages[:2]
        + [{"role": "user", "content": summary_content}]
        + self.messages[cut:]
    )
    await self.session.log(
        f"context: replaced {cut - 2} messages with notes"
        + (" (ledger pinned)" if anchor else "")
    )
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True

  def cut_unread(self) -> bool:
    """Truncates unread tool results as a last resort when context is full."""
    unread = [m for m in self.unread() if len(m["content"]) > 2 * UNREAD_KEEP]
    if not unread:
      return False
    share = None
    if self.context_window:
      rest = (
          self.estimate_prompt_tokens()
          - sum(len(m["content"]) for m in unread) // 4
      )
      share = (self.compact_at() - rest) * 4 // len(unread)
    for m in unread:
      size = len(m["content"])
      keep = size // 2 if share is None or share >= size - 100 else share
      m["content"] = clip(m["content"], max(UNREAD_KEEP, keep))
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True


def _should_skip_verification(
    session: taskbridge.Session,
    worker: Agent,
    guard_state: engineering_guard.GuardState,
) -> tuple[bool, str]:
  """Decides whether to bypass the Fresh-Context Blind Verifier loop."""
  if MAX_VERIFY_ROUNDS <= 0:
    return True, "MAX_VERIFY_ROUNDS<=0"
  if "do not create any other files" in session.instruction.lower():
    return True, "fast-path single-file/smoke instruction"
  if (
      worker.tool_turns < VERIFY_MIN_TURNS
      and not guard_state.deliverables
      and not guard_state.snapshot_paths
      and len(worker.written_files) < 3
  ):
    return True, f"below VERIFY_MIN_TURNS ({worker.tool_turns}<{VERIFY_MIN_TURNS})"
  left = session.time_left()
  min_time = max(240.0, worker.finish_margin * 2.5)
  if left is not None and left < min_time:
    return True, f"insufficient time left ({int(left)}s < {int(min_time)}s)"
  return False, ""


def _build_verifier_prompt(
    session: taskbridge.Session,
    summary: str,
    guard_state: engineering_guard.GuardState,
    audit: dict[str, Any],
    claims: dict[str, Any],
    written_files: set[str],
    round_idx: int,
) -> str:
  """Constructs the Fresh-Context Blind Verifier prompt."""
  anchor = engineering_guard.render_ledger_anchor(guard_state) or "(none recorded)"
  written = ", ".join(sorted(written_files)) if written_files else "(none tracked)"
  irreversible = (
      ", ".join(guard_state.irreversible_mcp_calls)
      if guard_state.irreversible_mcp_calls
      else "(none)"
  )
  claim_block = ""
  if guard_state.quantities or guard_state.decisions:
    claim_block = (
        "=== DETERMINISTIC CLAIM RECONCILIATION ===\n"
        f"{json.dumps({k: v for k, v in claims.items() if k != 'all_issues'}, ensure_ascii=False, indent=2)}\n\n"
    )
  return (
      f"Verification round {round_idx} of {MAX_VERIFY_ROUNDS}.\n\n"
      "=== RAW TASK INSTRUCTION ===\n"
      f"{session.instruction}\n\n"
      "=== WORKER CANDIDATE SUMMARY ===\n"
      f"{summary or '(empty summary)'}\n\n"
      "=== PINNED CONSTRAINT LEDGER ===\n"
      f"{anchor}\n\n"
      "=== FILES WRITTEN VIA TOOL CALLS ===\n"
      f"{written}\n\n"
      "=== IRREVERSIBLE MCP CALLS LOGGED ===\n"
      f"{irreversible}\n\n"
      "=== DETERMINISTIC AUDIT RESULT ===\n"
      f"{json.dumps(audit, ensure_ascii=False, indent=2)}\n\n"
      f"{claim_block}"
      "Independently audit the actual deliverables on disk against the raw task "
      "instruction. End with VERDICT: PASS or VERDICT: FAIL followed by "
      "numbered actionable defects."
  )


def _build_repair_prompt(
    audit: dict[str, Any],
    claims: dict[str, Any],
    verdict_text: str,
    round_idx: int,
) -> str:
  """Constructs the bounded repair prompt returned to the Worker."""
  audit_issues = (audit.get("issues") or [])[:5]
  audit_warnings = (audit.get("warnings") or [])[:3]
  claim_issues = (claims.get("issues") or [])[:5]
  parts = [
      (
          f"Independent verification round {round_idx} reported defects that"
          " must be fixed before finalizing."
      )
  ]
  if audit_issues:
    parts.append(
        "Deterministic deliverable audit issues:\n"
        + "\n".join(f"- {issue}" for issue in audit_issues)
    )
  if claim_issues:
    parts.append(
        "Cross-file quantity/decision mismatches (top 5):\n"
        + "\n".join(f"- {issue}" for issue in claim_issues)
    )
  if audit_warnings:
    parts.append(
        "Deliverable warnings (advisory):\n"
        + "\n".join(f"- {warn}" for warn in audit_warnings)
    )
  if verdict_text:
    parts.append(f"Blind Verifier report:\n{verdict_text}")
  parts.append(
      "Fix every defect directly on disk (recompute values with python3 if "
      "numerical), verify every deliverable with audit_deliverables, update "
      "ledger_upsert statuses, and reply without calling a tool with your "
      "updated final summary matching the final packaged files."
  )
  return "\n\n".join(parts)


def _qualify_unresolved_claims(summary: str, claims: dict[str, Any]) -> str:
  """Synchronizes stale leading claims and appends reconciliation notes when rounds end."""
  issues = claims.get("issues") or []
  if not issues:
    return summary

  rewrites = claims.get("final_message_rewrites") or []
  body_lines = summary.rstrip().splitlines()
  prepended_claims: list[str] = []

  for rw in rewrites:
    ent = str(rw.get("entity") or "").strip()
    field_name = str(rw.get("field") or rw.get("id") or "value").strip()
    labels = [str(x).strip() for x in (rw.get("labels") or [field_name]) if str(x).strip()]
    ver_num = str(rw.get("verified_formatted") or "").strip()
    unit = str(rw.get("unit") or "").strip()
    if not ver_num:
      continue
    unit_disp = "%" if unit == "%" else (f" {unit}" if unit else "")
    replaced_any = False
    if rw.get("kind") == "stale":
      stale_raws = [str(s) for s in (rw.get("stale_raws") or []) if str(s)]
      for lidx, line in enumerate(body_lines):
        if (
            ent
            and not re.search(rf"\b{re.escape(ent)}\b", line, re.IGNORECASE)
            and any(
                other_ent
                and re.search(rf"\b{re.escape(other_ent)}\b", line, re.IGNORECASE)
                for other_ent in {
                    str(o.get("entity") or "").strip()
                    for o in rewrites
                    if str(o.get("entity") or "").strip().lower() != ent.lower()
                }
            )
        ):
          continue
        if not any(
            re.search(rf"(?i)(?:`|\b){re.escape(lbl)}(?:`|\b)", line)
            or engineering_guard._norm_ident(lbl) in engineering_guard._norm_ident(line)
            for lbl in labels
        ):
          continue
        new_line = line
        for sraw in stale_raws:
          pat = re.compile(rf"(?<![\d.]){re.escape(sraw)}(?![\d.])")
          if pat.search(new_line):
            new_line = pat.sub(ver_num, new_line)
            replaced_any = True
        body_lines[lidx] = new_line
    if not replaced_any:
      prefix = f"[{ent}] " if ent else ""
      prepended_claims.append(f"{prefix}{field_name}: {ver_num}{unit_disp}")

  rewritten_body = "\n".join(body_lines).rstrip()
  if prepended_claims:
    header_line = "Verified deliverable values: " + "; ".join(
        dict.fromkeys(prepended_claims)
    )
    rewritten_body = (
        f"{header_line}\n\n{rewritten_body}" if rewritten_body else header_line
    )

  table = engineering_guard.render_verified_quantities_table(claims)
  lines = [
      rewritten_body,
      "",
      "### Verified File Reconciliation Note",
      (
          "The packaged deliverable files remain authoritative where summary text"
          " was synchronized after final verification:"
      ),
  ]
  for item in issues[:5]:
    lines.append(f"- {item}")
  if table:
    lines.extend(["", table])
  return "\n".join(lines).strip()


def _format_failed_restore_summary(
    base_summary: str,
    restore_result: dict[str, Any],
    rescan_audit: dict[str, Any],
) -> str:
  """Reports actual on-disk verification status after a failed or partial restore."""
  restore_issues = restore_result.get("issues") or [
      restore_result.get("reason", "restore incomplete")
  ]
  unverified = rescan_audit.get("issues") or []
  checked_ok = [
      item["path"]
      for item in (rescan_audit.get("checked") or [])
      if item.get("ok")
  ]
  lines = [
      base_summary.rstrip(),
      "",
      "### Unverified Deliverable Status",
      (
          "Warning: automatic rollback to the pre-repair snapshot did not complete."
          " Deliverable files were rescanned directly on disk:"
      ),
      f"- Verified readable files: {', '.join(checked_ok) if checked_ok else 'none'}",
      f"- Rollback errors: {'; '.join(str(x) for x in restore_issues[:5])}",
  ]
  if unverified:
    lines.append(
        f"- Remaining unverified file issues: {'; '.join(str(x) for x in unverified[:5])}"
    )
  return "\n".join(lines).strip()


def _effective_target_paths(
    session: Any,
    worker: Agent,
    guard_state: engineering_guard.GuardState,
) -> list[str]:
  """Returns deliverables to audit/snapshot, including tracked snapshots and written_files."""
  tracked: list[str] = []
  if guard_state.deliverables:
    tracked.extend(guard_state.deliverables)
  elif hasattr(session, "exec") and worker.written_files:
    tracked.extend(sorted(worker.written_files))
  if hasattr(session, "exec") or guard_state.deliverables:
    tracked.extend(guard_state.snapshot_paths)
    tracked.extend(guard_state.repair_candidate_paths)
  return list(dict.fromkeys(tracked))


def _use_default_deliverables(
    guard_state: engineering_guard.GuardState, target_paths: list[str]
) -> bool:
  """Returns True when `target_paths` matches `guard_state.deliverables` verbatim."""
  return bool(guard_state.deliverables) and list(
      dict.fromkeys(guard_state.deliverables)
  ) == list(target_paths)


def _claims_non_regressing(
    claims_ok: bool,
    claims_unresolved: int,
    prior_bundle: dict[str, Any] | None,
) -> bool:
  """Returns True unless `claims_ok` or `claims_unresolved` regressed vs `prior_bundle`."""
  if prior_bundle is None or not prior_bundle.get("summary_verified"):
    return True
  prior_ok = bool(prior_bundle.get("claims_ok"))
  prior_unres = int(prior_bundle.get("claims_unresolved", 0))
  if prior_ok and not claims_ok:
    return False
  return not (prior_ok and claims_ok and claims_unresolved > prior_unres)


async def _prepare_pre_repair_bundle(
    session: taskbridge.Session,
    guard_state: engineering_guard.GuardState,
    target_paths: list[str],
    audit: dict[str, Any],
    claims_ok: bool,
    summary: str,
    *,
    claims_unresolved: int = 0,
    log_snapshot: bool = True,
    allow_summary_pairing: bool = True,
) -> dict[str, Any]:
  """Snapshots valid deliverables and binds `summary` only to matching SHA-256 digests."""
  existing = guard_state.incumbent_bundle
  audit_ok = bool(audit.get("ok", True))
  audit_digests = dict(audit.get("digests") or {})
  can_promote = audit_ok and _claims_non_regressing(
      claims_ok, claims_unresolved, existing
  )

  if can_promote:
    if not target_paths and not guard_state.has_snapshot:
      return engineering_guard.capture_state_bundle(
          guard_state,
          summary if allow_summary_pairing else "",
          summary_verified=allow_summary_pairing,
          claims_ok=claims_ok if allow_summary_pairing else False,
          claims_unresolved=claims_unresolved,
      )
    if target_paths:
      snap = (
          await engineering_guard.snapshot_incumbent_direct(session, guard_state)
          if _use_default_deliverables(guard_state, target_paths)
          else await engineering_guard.snapshot_incumbent_direct(
              session, guard_state, target_paths
          )
      )
      if log_snapshot:
        await session.log(
            f"[guard] pre-repair snapshot: ok={snap.get('ok')}"
            f" reason={snap.get('reason', '')}"
        )
      snap_digests = dict(
          snap.get("digests") or guard_state.snapshot_digests or {}
      )
      has_any_digests = bool(audit_digests) or bool(snap_digests)
      digests_verified = (
          bool(audit_digests)
          and bool(snap_digests)
          and snap_digests == audit_digests
      )
      same_as_existing_backup = guard_state.has_snapshot and digests_verified
      if has_any_digests:
        can_pair_summary = (
            allow_summary_pairing
            and (bool(snap.get("ok")) or same_as_existing_backup)
            and digests_verified
        )
      else:
        # Unit-test mocks without byte files/digests
        can_pair_summary = allow_summary_pairing and bool(snap.get("ok"))
      if can_pair_summary:
        return engineering_guard.capture_state_bundle(
            guard_state,
            summary,
            summary_verified=True,
            claims_ok=claims_ok,
            claims_unresolved=claims_unresolved,
        )
      if not allow_summary_pairing and (
          bool(snap.get("ok")) or same_as_existing_backup
      ):
        return engineering_guard.capture_state_bundle(
            guard_state, "", summary_verified=False, claims_ok=False
        )

  if guard_state.incumbent_bundle is not None:
    return guard_state.incumbent_bundle
  return engineering_guard.capture_state_bundle(
      guard_state, "", summary_verified=False, claims_ok=False
  )


async def _finalize_post_repair(
    session: taskbridge.Session,
    worker: Agent,
    guard_state: engineering_guard.GuardState,
    pre_repair_bundle: dict[str, Any],
    candidate_summary: str,
    round_label: str,
    is_final_round: bool,
    repair_completed: bool = True,
) -> str:
  """Validates staged repair output, committing on pass or restoring paired state on failure."""
  target_paths = _effective_target_paths(session, worker, guard_state)
  use_default = _use_default_deliverables(guard_state, target_paths)
  if target_paths:
    audit_after = (
        await engineering_guard.audit_deliverables_direct(session, guard_state)
        if use_default
        else await engineering_guard.audit_deliverables_direct(
            session, guard_state, target_paths
        )
    )
  else:
    audit_after = {
        "ok": True,
        "checked": [],
        "digests": {},
        "issues": [],
        "warnings": [],
        "skipped": [],
    }
  await session.log(
      f"[{round_label}] post-repair audit"
      f" ok={audit_after.get('ok')}"
      f" completed={repair_completed}"
      f" issues={len(audit_after.get('issues') or [])}"
  )

  if not repair_completed or not audit_after.get("ok"):
    failure_issues = list(audit_after.get("issues") or [])
    if not repair_completed and not failure_issues:
      failure_issues.append("repair pass interrupted before producing a verified summary")
    if guard_state.has_snapshot:
      restored = await engineering_guard.restore_incumbent(
          session, guard_state
      )
      restored_set = set(restored.get("restored") or [])
      expected_set = (
          set(pre_repair_bundle.get("snapshot_paths") or [])
          | set(pre_repair_bundle.get("deliverables") or [])
          | set(target_paths)
      )
      expected_digests = dict(pre_repair_bundle.get("snapshot_digests") or {})
      restored_digests = dict(restored.get("digests") or {})
      if bool(restored.get("ok")) and expected_digests and not restored_digests:
        verify_audit = await engineering_guard.audit_deliverables_direct(
            session, guard_state, list(expected_digests)
        )
        restored_digests = dict(verify_audit.get("digests") or {})
      digests_match = (not expected_digests) or (
          bool(restored_digests)
          and all(
              restored_digests.get(path) == digest
              for path, digest in expected_digests.items()
          )
      )
      full_coverage = (
          bool(restored.get("ok"))
          and (not expected_set or expected_set <= restored_set)
          and digests_match
      )
      await session.log(
          f"[guard] rollback restore_incumbent: ok={restored.get('ok')}"
          f" full_coverage={full_coverage}"
          f" digests_match={digests_match}"
          f" restored={restored.get('restored', [])}"
      )
      if full_coverage:
        paired_summary = await engineering_guard.apply_state_bundle(
            session, guard_state, pre_repair_bundle
        )
        if not pre_repair_bundle.get("summary_verified"):
          rebuilt_summary = (
              await engineering_guard.rebuild_unverified_summary_from_disk(
                  session, guard_state, failure_issues
              )
          )
          session.final_message = rebuilt_summary
          worker.append_user(
              "Notice: post-repair check failed "
              f"({json.dumps(failure_issues)}) and no verified summary was "
              "paired with the earlier snapshot. Deliverables were restored "
              "and the summary was rebuilt directly from restored files."
          )
          return rebuilt_summary
        if is_final_round and (guard_state.quantities or guard_state.decisions):
          claims_restored = await engineering_guard.reconcile_claims(
              session, guard_state, paired_summary, max_issues=5
          )
          if not claims_restored.get("ok"):
            paired_summary = _qualify_unresolved_claims(
                paired_summary, claims_restored
            )
        session.final_message = paired_summary
        worker.append_user(
            "Notice: post-repair check failed "
            f"({json.dumps(failure_issues)}). "
            "Deliverables and summary were restored from the verified "
            "pre-repair incumbent snapshot."
        )
        return paired_summary
      rescan_targets = sorted(expected_set) if expected_set else target_paths
      rescan = (
          await engineering_guard.audit_deliverables_direct(session, guard_state)
          if _use_default_deliverables(guard_state, rescan_targets)
          else await engineering_guard.audit_deliverables_direct(
              session, guard_state, rescan_targets
          )
      )
      restore_err = dict(restored)
      if restored.get("ok") and not full_coverage:
        if not digests_match:
          restore_err["issues"] = [
              "restored file SHA-256 digests did not match bound snapshot bundle"
          ]
        else:
          missing_cov = sorted(expected_set - restored_set)
          restore_err["issues"] = [
              f"partial snapshot coverage; unbacked files: {', '.join(missing_cov)}"
          ]
      readable_paths = [
          item["path"]
          for item in (rescan.get("checked") or [])
          if item.get("ok")
      ]
      disk_facts_base = await engineering_guard.extract_readable_facts_summary(
          session, guard_state, readable_paths
      )
      degraded = _format_failed_restore_summary(
          disk_facts_base,
          restore_err,
          rescan,
      )
      session.final_message = degraded
      worker.append_user(
          "Notice: post-repair check failed and rollback restoration was "
          f"incomplete ({json.dumps(restore_err.get('issues') or [])}); "
          f"current on-disk issues: {json.dumps(rescan.get('issues') or [])}."
      )
      return degraded

    readable_no_snap = [
        item["path"]
        for item in (audit_after.get("checked") or [])
        if item.get("ok")
    ]
    disk_facts_no_snap = await engineering_guard.extract_readable_facts_summary(
        session, guard_state, readable_no_snap
    )
    degraded = _format_failed_restore_summary(
        disk_facts_no_snap,
        {"issues": ["no verified pre-repair snapshot available"]},
        {**audit_after, "issues": failure_issues},
    )
    session.final_message = degraded
    return degraded

  if guard_state.quantities or guard_state.decisions:
    claims_after = await engineering_guard.reconcile_claims(
        session, guard_state, candidate_summary, max_issues=5
    )
  else:
    claims_after = {"ok": True, "issues": [], "counts": {}}
  claims_after_ok = bool(claims_after.get("ok", True))
  claims_after_unres = int((claims_after.get("counts") or {}).get("unresolved", 0))

  if guard_state.has_repair_candidate:
    after_digests = dict(audit_after.get("digests") or {})
    candidate_matches_final = bool(after_digests) and (
        guard_state.repair_candidate_digests == after_digests
    )
    if _claims_non_regressing(
        claims_after_ok, claims_after_unres, pre_repair_bundle
    ) and candidate_matches_final:
      promoted = await engineering_guard.promote_repair_snapshot(
          session, guard_state
      )
      if promoted.get("ok"):
        engineering_guard.capture_state_bundle(
            guard_state,
            candidate_summary,
            summary_verified=True,
            claims_ok=claims_after_ok,
            claims_unresolved=claims_after_unres,
        )
    else:
      guard_state.has_repair_candidate = False
      guard_state.repair_candidate_paths = []
      guard_state.repair_candidate_digests = {}

  if not claims_after_ok and is_final_round:
    candidate_summary = _qualify_unresolved_claims(
        candidate_summary, claims_after
    )

  session.final_message = candidate_summary
  return candidate_summary


async def _recover_or_disclose_failed_audit_on_low_time(
    session: taskbridge.Session,
    worker: Agent,
    guard_state: engineering_guard.GuardState,
    pre_repair_bundle: dict[str, Any] | None,
    current_summary: str,
    audit: dict[str, Any],
    round_label: str,
) -> str:
  """Restores a verified snapshot or discloses failed audit checks when repair time is low."""
  left = session.time_left()
  bundle = (
      pre_repair_bundle
      if pre_repair_bundle is not None
      else (
          guard_state.incumbent_bundle
          if guard_state.incumbent_bundle is not None
          else engineering_guard.capture_state_bundle(
              guard_state, "", summary_verified=False, claims_ok=False
          )
      )
  )
  if guard_state.has_snapshot and (left is None or left >= 5):
    return await _finalize_post_repair(
        session,
        worker,
        guard_state,
        bundle,
        current_summary,
        round_label,
        is_final_round=True,
        repair_completed=False,
    )
  readable_paths = [
      item["path"]
      for item in (audit.get("checked") or [])
      if item.get("ok")
  ]
  disk_facts = (
      await engineering_guard.extract_readable_facts_summary(
          session, guard_state, readable_paths
      )
      if (left is None or left >= 5)
      else ""
  )
  reason_msg = (
      "insufficient time remaining for snapshot rollback"
      if guard_state.has_snapshot
      else "no verified pre-repair snapshot available"
  )
  degraded = _format_failed_restore_summary(
      disk_facts,
      {"issues": [reason_msg]},
      audit,
  )
  session.final_message = degraded
  return degraded


async def solve(session: taskbridge.Session) -> str:
  """Runs Worker + Claim Reconciliation + Blind Verifier + Paired Rollback loop."""
  print(
      f"task: workdir {session.workdir}, model {MODEL},"
      f" {len(session.mcp_servers)} MCP server(s)",
      file=sys.stderr,
  )
  guard_state = engineering_guard.GuardState(
      session_id=str(session.task.get("session") or "default"),
      workdir=session.workdir,
  )
  worker = Agent(session, guard_state=guard_state, read_only=False)
  summary = await worker.run()
  if summary:
    session.final_message = summary
  else:
    summary = session.final_message

  skip, reason = _should_skip_verification(session, worker, guard_state)
  if skip:
    await session.log(f"[verify] skipped: {reason}")
    if "do not create any other files" not in session.instruction.lower():
      target_skip = _effective_target_paths(session, worker, guard_state)
      left_skip = session.time_left()
      if (
          reason.startswith("insufficient time left")
          and target_skip
          and (left_skip is None or left_skip >= 5)
      ):
        audit_skip = (
            await engineering_guard.audit_deliverables_direct(
                session, guard_state
            )
            if _use_default_deliverables(guard_state, target_skip)
            else await engineering_guard.audit_deliverables_direct(
                session, guard_state, target_skip
            )
        )
        if not audit_skip.get("ok", True):
          return await _recover_or_disclose_failed_audit_on_low_time(
              session,
              worker,
              guard_state,
              guard_state.incumbent_bundle,
              summary,
              audit_skip,
              "low-time-skip",
          )
    if "do not create any other files" not in session.instruction.lower() and (
        guard_state.quantities or guard_state.decisions
    ):
      claims = await engineering_guard.reconcile_claims(
          session, guard_state, summary, max_issues=5
      )
      if not claims.get("ok"):
        left = session.time_left()
        if MAX_VERIFY_ROUNDS > 0 and (
            left is None or left >= worker.finish_margin + 60
        ):
          target_pre = _effective_target_paths(session, worker, guard_state)
          audit_pre = (
              (
                  await engineering_guard.audit_deliverables_direct(
                      session, guard_state
                  )
                  if _use_default_deliverables(guard_state, target_pre)
                  else await engineering_guard.audit_deliverables_direct(
                      session, guard_state, target_pre
                  )
              )
              if target_pre
              else {"ok": True, "checked": [], "digests": {}, "issues": []}
          )
          pre_unres = int((claims.get("counts") or {}).get("unresolved", 0))
          pre_bundle = await _prepare_pre_repair_bundle(
              session,
              guard_state,
              target_pre,
              audit_pre,
              False,
              summary,
              claims_unresolved=pre_unres,
              log_snapshot=False,
          )
          repair_prompt = _build_repair_prompt(audit_pre, claims, "", 1)
          guard_state.in_repair = True
          try:
            repaired = await worker.continue_with_prompt(
                repair_prompt,
                max_turns=REPAIR_MAX_TURNS,
                update_final=False,
            )
          except (OutOfTime, CutOff, openai.OpenAIError, StreamCut):
            repaired = ""
          finally:
            guard_state.in_repair = False
          done_ok = bool(repaired and repaired.strip())
          summary = await _finalize_post_repair(
              session,
              worker,
              guard_state,
              pre_bundle,
              repaired if done_ok else summary,
              "claim-sync",
              is_final_round=True,
              repair_completed=done_ok,
          )
        else:
          summary = _qualify_unresolved_claims(summary, claims)
          session.final_message = summary
    return summary or session.final_message

  min_verify_time = max(240.0, worker.finish_margin * 2.5)
  for round_idx in range(1, MAX_VERIFY_ROUNDS + 1):
    left = session.time_left()
    if left is not None and left < min_verify_time:
      await session.log(
          f"[verify] stopping before round {round_idx}: {int(left)}s left"
      )
      target_late = _effective_target_paths(session, worker, guard_state)
      if target_late and left >= 5:
        audit_late = (
            await engineering_guard.audit_deliverables_direct(
                session, guard_state
            )
            if _use_default_deliverables(guard_state, target_late)
            else await engineering_guard.audit_deliverables_direct(
                session, guard_state, target_late
            )
        )
        if not audit_late.get("ok", True):
          summary = await _recover_or_disclose_failed_audit_on_low_time(
              session,
              worker,
              guard_state,
              guard_state.incumbent_bundle,
              summary,
              audit_late,
              f"verify round {round_idx} low-time",
          )
          break
      if guard_state.quantities or guard_state.decisions:
        claims_late = await engineering_guard.reconcile_claims(
            session, guard_state, summary, max_issues=5
        )
        if not claims_late.get("ok"):
          summary = _qualify_unresolved_claims(summary, claims_late)
          session.final_message = summary
      break

    target_paths = _effective_target_paths(session, worker, guard_state)
    if target_paths:
      audit = (
          await engineering_guard.audit_deliverables_direct(
              session, guard_state
          )
          if _use_default_deliverables(guard_state, target_paths)
          else await engineering_guard.audit_deliverables_direct(
              session, guard_state, target_paths
          )
      )
    else:
      audit = {
          "ok": True,
          "checked": [],
          "digests": {},
          "issues": [],
          "warnings": [],
          "skipped": [],
      }
    audit_ok = bool(audit.get("ok", True))

    if guard_state.quantities or guard_state.decisions:
      claims = await engineering_guard.reconcile_claims(
          session, guard_state, summary, max_issues=5
      )
    else:
      claims = {"ok": True, "issues": [], "warnings": [], "counts": {}}
    claims_ok = bool(claims.get("ok", True))
    claims_unres = int((claims.get("counts") or {}).get("unresolved", 0))

    await session.log(
        f"[verify round {round_idx}/{MAX_VERIFY_ROUNDS}] audit"
        f" ok={audit_ok} checked={len(audit.get('checked') or [])}"
        f" issues={len(audit.get('issues') or [])}"
        f" claims_ok={claims_ok}"
    )

    verifier = Agent(
        session,
        guard_state=guard_state,
        read_only=True,
        shared_mcp=worker.mcp,
    )
    verifier.inherit_transport(worker)
    verify_prompt = _build_verifier_prompt(
        session,
        summary,
        guard_state,
        audit,
        claims,
        worker.written_files,
        round_idx,
    )
    try:
      verdict_text = await verifier.run_verifier(
          verify_prompt, max_turns=VERIFY_MAX_TURNS
      )
      worker.inherit_transport(verifier)
      verdict_status = parse_verifier_verdict_status(verdict_text)
    except (OutOfTime, CutOff, openai.OpenAIError, StreamCut) as exc:
      await session.log(
          f"[verify round {round_idx}] verifier call failed ({str(exc)[:200]})"
      )
      verdict_text = ""
      verdict_status = "indeterminate"

    late_changed = False
    post_target_paths = _effective_target_paths(session, worker, guard_state)
    if post_target_paths or target_paths:
      pre_digests = dict(audit.get("digests") or {})
      post_audit = (
          await engineering_guard.audit_deliverables_direct(
              session, guard_state
          )
          if _use_default_deliverables(guard_state, post_target_paths)
          else await engineering_guard.audit_deliverables_direct(
              session, guard_state, post_target_paths
          )
      )
      post_digests = dict(post_audit.get("digests") or {})
      post_audit_ok = bool(post_audit.get("ok", True))
      if (
          post_target_paths != target_paths
          or (bool(pre_digests or post_digests) and post_digests != pre_digests)
          or post_audit_ok != audit_ok
      ):
        late_changed = True
        target_paths = post_target_paths
        audit = post_audit
        audit_ok = post_audit_ok
        if guard_state.quantities or guard_state.decisions:
          claims = await engineering_guard.reconcile_claims(
              session, guard_state, summary, max_issues=5
          )
          claims_ok = bool(claims.get("ok", True))
          claims_unres = int((claims.get("counts") or {}).get("unresolved", 0))
        await session.log(
            f"[verify round {round_idx}] deliverable change detected during"
            f" verification (audit_ok={audit_ok}, claims_ok={claims_ok})"
        )

    if (
        not late_changed
        and verdict_status == "pass"
        and (not target_paths or audit_ok)
        and claims_ok
    ):
      await session.log(f"[verify round {round_idx}] VERDICT: PASS")
      break

    if (
        not late_changed
        and verdict_status == "indeterminate"
        and (not target_paths or audit_ok)
        and claims_ok
    ):
      await session.log(
          f"[verify round {round_idx}] VERDICT: INDETERMINATE"
          " (preserving last verified answer without blind repair)"
      )
      break

    await session.log(
        f"[verify round {round_idx}] VERDICT: {verdict_status.upper()}"
        f" (audit_ok={audit_ok}, claims_ok={claims_ok}, late_changed={late_changed})"
    )

    pre_repair_bundle = await _prepare_pre_repair_bundle(
        session,
        guard_state,
        target_paths,
        audit,
        claims_ok,
        summary,
        claims_unresolved=claims_unres,
        log_snapshot=True,
        allow_summary_pairing=not late_changed,
    )

    left = session.time_left()
    if left is not None and left < worker.finish_margin + 60:
      await session.log(
          f"[verify round {round_idx}] skipping repair: {int(left)}s left"
      )
      if target_paths and not audit_ok:
        summary = await _recover_or_disclose_failed_audit_on_low_time(
            session,
            worker,
            guard_state,
            pre_repair_bundle,
            summary,
            audit,
            f"verify round {round_idx} low-time",
        )
        break
      if late_changed and target_paths:
        summary = await engineering_guard.rebuild_unverified_summary_from_disk(
            session,
            guard_state,
            [
                (
                    "deliverables modified on disk during verification without"
                    " remaining time for re-verification"
                )
            ],
        )
        session.final_message = summary
        break
      if not claims_ok:
        summary = _qualify_unresolved_claims(summary, claims)
        session.final_message = summary
      break

    verdict_for_repair = verdict_text if verdict_status == "fail" else ""
    if late_changed:
      late_note = (
          "Deliverable files changed on disk during verification; inspect the"
          " current files on disk, verify every requirement, and reply with an"
          " updated final summary matching the packaged files."
      )
      verdict_for_repair = (
          f"{late_note}\n\n{verdict_for_repair}"
          if verdict_for_repair
          else late_note
      )
    repair_prompt = _build_repair_prompt(
        audit,
        claims,
        verdict_for_repair,
        round_idx,
    )
    guard_state.in_repair = True
    try:
      repaired = await worker.continue_with_prompt(
          repair_prompt,
          max_turns=REPAIR_MAX_TURNS,
          update_final=False,
      )
    except (OutOfTime, CutOff, openai.OpenAIError, StreamCut):
      repaired = ""
    finally:
      guard_state.in_repair = False

    done_ok = bool(repaired and repaired.strip())
    summary = await _finalize_post_repair(
        session,
        worker,
        guard_state,
        pre_repair_bundle,
        repaired if done_ok else summary,
        f"verify round {round_idx}",
        is_final_round=(round_idx == MAX_VERIFY_ROUNDS),
        repair_completed=done_ok,
    )

  return summary or session.final_message


if __name__ == "__main__":
  taskbridge.run(solve)
