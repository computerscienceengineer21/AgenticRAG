"""Per-step detail payloads shown in the playground's Execution Inspector.

The timeline built from :mod:`packages.core.step_events` says *that* a step ran.
This module records *what it did* — the SQL a table step fired and the rows it got
back, the prompt generation sent and the answer it produced — as a list of typed
sections keyed by the same ``step_id`` the timeline rows use.

Sections carry a ``kind`` discriminator so the UI renders every agent through one
switch; adding an agent needs no frontend change.

Capture is opt-in per request (``context.metadata["capture_step_details"]``, set
from the ``include_debug`` parameter) because prompts and result sets are large
and have no place in a production response.

Lives in ``packages.core`` alongside ``step_events`` so agents can record without
importing the orchestrator.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from packages.core.context import ExecutionContext

# Caps applied at the source. A prompt with a full context block is routinely tens
# of thousands of characters and a row-level table can be thousands of rows; the
# whole payload rides on the final SSE frame, so it is bounded here rather than
# left to the browser.
MAX_TEXT_CHARS = 20_000
MAX_TABLE_ROWS = 50
MAX_TABLE_COLUMNS = 30
MAX_CHUNKS = 20
MAX_CHUNK_CHARS = 2_000
MAX_CELL_CHARS = 500

_CAPTURE_FLAG = "capture_step_details"
_DETAILS_KEY = "step_details"
_CURRENT_STEP_KEY = "current_step_id"


def capture_enabled(context: ExecutionContext | None) -> bool:
    """Whether this request asked for step details."""
    if context is None:
        return False
    return bool(getattr(context, "metadata", {}).get(_CAPTURE_FLAG))


def set_current_step(context: ExecutionContext | None, step_id: str | None) -> None:
    """Name the step that subsequent unqualified recordings belong to.

    The orchestrator sets this around each plan step so code far down the stack —
    a generation strategy, say — can record without knowing its plan step id.
    Agents that emit their own timeline rows pass ``step_id`` explicitly instead.
    """
    if context is None:
        return
    metadata = getattr(context, "metadata", None)
    if metadata is None:
        return
    if step_id is None:
        metadata.pop(_CURRENT_STEP_KEY, None)
    else:
        metadata[_CURRENT_STEP_KEY] = step_id


def current_step_id(context: ExecutionContext | None) -> Optional[str]:
    """The plan step currently running, if any.

    An agent that emits its own timeline row uses this to emit against the
    orchestrator's row instead of creating a second one for the same work.
    """
    if context is None:
        return None
    value = getattr(context, "metadata", {}).get(_CURRENT_STEP_KEY)
    return str(value) if value else None


def record_step_detail(
    context: ExecutionContext | None,
    *,
    sections: Sequence[Mapping[str, Any] | None],
    step_id: str | None = None,
    agent_name: str | None = None,
    label: str | None = None,
) -> None:
    """Attach detail sections to a timeline step.

    Recording must never break business logic, so a disabled capture, a missing
    context and any internal failure are all silent no-ops (mirrors
    :func:`packages.core.step_events.emit_step_event`).

    Repeated calls for the same ``step_id`` merge: the orchestrator records what it
    can see from the outside (model, timings, chunks) while the agent itself
    records what only it knows (the prompt, the SQL), and the UI sees one entry.

    Args:
        context: Execution context carrying the capture flag and the accumulator.
        sections: Section dicts from the builders below. ``None`` entries are
            dropped so callers can inline conditionals.
        step_id: Timeline step to attach to. Defaults to the step the orchestrator
            most recently entered.
        agent_name: Agent that produced the step, for the dialog subtitle.
        label: Human label, when the caller has a better one than the agent name.
    """
    if not capture_enabled(context):
        return
    try:
        metadata = context.metadata  # type: ignore[union-attr]
        resolved_id = step_id or metadata.get(_CURRENT_STEP_KEY)
        if not resolved_id:
            return

        clean_sections = [dict(section) for section in sections if section]
        details: List[Dict[str, Any]] = metadata.setdefault(_DETAILS_KEY, [])

        for entry in details:
            if entry.get("step_id") == resolved_id:
                entry["sections"].extend(clean_sections)
                # Later callers only fill gaps — the first namer wins, so the
                # agent's own "Table query" is not overwritten by "TableQueryAgent".
                if agent_name and not entry.get("agent_name"):
                    entry["agent_name"] = agent_name
                if label and not entry.get("label"):
                    entry["label"] = label
                return

        details.append(
            {
                "step_id": str(resolved_id),
                "agent_name": agent_name,
                "label": label,
                "sections": clean_sections,
            }
        )
    except Exception:
        pass


def has_step_detail(context: ExecutionContext | None, step_id: str) -> bool:
    """Whether something already recorded against this step.

    Lets an outer caller skip sections an inner one has covered better — the
    orchestrator sees a generation step's model and answer, but the strategy that
    ran it also has the prompt, so the strategy's account wins when present.
    """
    if context is None:
        return False
    details = getattr(context, "metadata", {}).get(_DETAILS_KEY) or []
    return any(entry.get("step_id") == step_id for entry in details)


def collected_step_details(context: ExecutionContext | None) -> List[Dict[str, Any]]:
    """Everything recorded so far, ready to drop into ``execution_debug``."""
    if context is None:
        return []
    return list(getattr(context, "metadata", {}).get(_DETAILS_KEY) or [])


# ----------------------------------------------------------------------
# Section builders
# ----------------------------------------------------------------------


def _truncate(value: str, limit: int) -> tuple[str, bool]:
    if len(value) <= limit:
        return value, False
    return value[:limit], True


def text_section(title: str, content: Any) -> Optional[Dict[str, Any]]:
    """Free-form prose or a prompt. Returns ``None`` for empty content."""
    if content is None:
        return None
    text = content if isinstance(content, str) else str(content)
    if not text.strip():
        return None
    body, truncated = _truncate(text, MAX_TEXT_CHARS)
    return {"kind": "text", "title": title, "content": body, "truncated": truncated}


def code_section(title: str, content: Any, language: str = "sql") -> Optional[Dict[str, Any]]:
    """Machine text worth monospacing and copying — SQL, JSON, a schema."""
    section = text_section(title, content)
    if section is None:
        return None
    section["kind"] = "code"
    section["language"] = language
    return section


def kv_section(title: str, items: Mapping[str, Any] | Iterable[tuple[str, Any]]) -> Optional[Dict[str, Any]]:
    """Scalar facts about the step. Entries with empty values are dropped."""
    pairs = items.items() if isinstance(items, Mapping) else items
    rendered = []
    for label, value in pairs:
        if value is None or value == "" or value == []:
            continue
        if isinstance(value, (list, tuple, set)):
            text = ", ".join(str(item) for item in value)
        elif isinstance(value, bool):
            text = "yes" if value else "no"
        else:
            text = str(value)
        cropped, _ = _truncate(text, MAX_CELL_CHARS)
        rendered.append({"label": str(label), "value": cropped})
    if not rendered:
        return None
    return {"kind": "kv", "title": title, "items": rendered}


def table_section(
    title: str,
    columns: Sequence[Any] | None,
    rows: Sequence[Sequence[Any]] | None,
    *,
    empty_note: str | None = None,
) -> Optional[Dict[str, Any]]:
    """A result set. Cells are stringified so the payload stays JSON-safe.

    Args:
        empty_note: Shown in place of the table when there is nothing to render.
            Without it an empty result drops the block entirely, which is exactly
            backwards for a failed step — "no rows, and here is why" is the most
            useful thing that step can say.
    """
    if not columns and not rows:
        if empty_note is None:
            return None
        return {
            "kind": "table",
            "title": title,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "empty_note": empty_note,
        }
    kept_columns = [str(column) for column in (columns or [])][:MAX_TABLE_COLUMNS]
    column_overflow = len(columns or []) > MAX_TABLE_COLUMNS

    kept_rows: List[List[str]] = []
    for row in (rows or [])[:MAX_TABLE_ROWS]:
        cells = []
        for cell in list(row)[:MAX_TABLE_COLUMNS]:
            text = "" if cell is None else str(cell)
            cropped, _ = _truncate(text, MAX_CELL_CHARS)
            cells.append(cropped)
        kept_rows.append(cells)

    return {
        "kind": "table",
        "title": title,
        "columns": kept_columns,
        "rows": kept_rows,
        "row_count": len(rows or []),
        "truncated": column_overflow or len(rows or []) > MAX_TABLE_ROWS,
        # Columns without rows is a real outcome — a query that bound correctly
        # and matched nothing — so the note applies there too.
        "empty_note": empty_note if not kept_rows else None,
    }


def chunks_section(
    title: str,
    chunks: Sequence[Any] | None,
    scores: Sequence[float] | None = None,
) -> Optional[Dict[str, Any]]:
    """Evidence passages, optionally paired with their retrieval/rerank scores.

    Accepts either ``Chunk`` objects or the already-serialized dicts the
    orchestrator keeps in its evaluation payload.
    """
    if not chunks:
        return None

    def _field(item: Any, name: str) -> Any:
        if isinstance(item, Mapping):
            return item.get(name)
        return getattr(item, name, None)

    rendered = []
    for index, chunk in enumerate(list(chunks)[:MAX_CHUNKS]):
        content = _field(chunk, "content") or ""
        body, truncated = _truncate(str(content), MAX_CHUNK_CHARS)
        metadata = _field(chunk, "metadata")
        metadata = metadata if isinstance(metadata, Mapping) else {}
        score = None
        if scores is not None and index < len(scores):
            try:
                score = round(float(scores[index]), 4)
            except (TypeError, ValueError):
                score = None
        rendered.append(
            {
                "id": str(_field(chunk, "id") or ""),
                "content": body,
                "truncated": truncated,
                "score": score,
                "document_id": (
                    str(_field(chunk, "document_id"))
                    if _field(chunk, "document_id") is not None
                    else None
                ),
                "filename": (
                    str(_field(chunk, "filename") or metadata.get("filename"))
                    if (_field(chunk, "filename") or metadata.get("filename"))
                    else None
                ),
                "page_start": _field(chunk, "page_start") or metadata.get("page_start"),
            }
        )

    return {
        "kind": "chunks",
        "title": title,
        "chunks": rendered,
        "total": len(chunks),
        "truncated": len(chunks) > MAX_CHUNKS,
    }
