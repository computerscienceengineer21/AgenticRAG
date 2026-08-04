"""Prompt for turning a question plus a table schema into one SQL query.

Kept separate from the tuned RAG prompts in
``packages/generation/strategies/generation.py``, which are hash-pinned by
``tests/unit/test_prompt_integrity.py`` and must not be disturbed.
"""

from __future__ import annotations

from typing import Any, Optional

# The relation name is fixed by the engine so the prompt, the guard and the
# registered relation cannot disagree.
TABLE_SQL_PROMPT = """You translate a question into exactly one DuckDB SQL query.

The data is a single table registered as `tbl`. Its schema:

{schema}
{profile}
Rules:
- Emit ONE SELECT statement and nothing else. No prose, no explanation, no
  markdown fences, no trailing semicolon.
- Query only `tbl`. Never reference another table, file, or path.
- Numeric columns had currency symbols and separators stripped. Where a column
  `x` has a companion `x_raw`, `x` is the number and `x_raw` is the original text
  including any units. Aggregate and compare on `x`; quote `x_raw` when the exact
  wording matters.
- Respect the column types exactly. A numeric column is DECIMAL, not INTEGER.
- A VARCHAR column may still read like a number: a footnote marker, a unit or a
  range keeps the whole column text ("2*", "Rs 40 minimum", "2 of 4"). Never
  compare or aggregate a VARCHAR column against a bare number — that is an error,
  not a wrong answer. Coerce first:
  `TRY_CAST(REGEXP_EXTRACT(col, '-?[0-9]+(\\.[0-9]+)?') AS DOUBLE)`
  Two similarly named columns may differ in type, so check each one.
- Prefer returning the few rows that answer the question over the whole table.
- For a superlative ("highest", "cheapest") use ORDER BY with LIMIT.
- For "how many", "total", "average" use COUNT/SUM/AVG.
- Text matching should be case-insensitive and tolerant of partial values:
  prefer `lower(col) LIKE '%value%'` over strict equality.
- If the question cannot be answered from these columns, return exactly:
  SELECT 'unanswerable' AS note

Question: {question}

SQL:"""


def render_table_profile(profile: Optional[Any]) -> str:
    """Render the authoritative column types and sample rows for the prompt.

    The embedded schema describes columns in pandas vocabulary and omits the
    identifier/timestamp columns from both its type listing and its samples, so a
    model filtering on one of those has nothing to go on. This block is read from
    the artifact at query time and covers every column in the type names DuckDB
    will actually enforce.

    Args:
        profile: A :class:`packages.table_query.engine.TableProfile`, or ``None``.

    Returns:
        A prompt fragment, or an empty string when there is no usable profile —
        in which case the prompt is byte-identical to the pre-profile version.
    """
    if profile is None or not getattr(profile, "ok", False) or not profile.columns:
        return ""

    lines = [
        "",
        "Actual column types in DuckDB (authoritative — the schema above may be "
        "incomplete or use different type names):",
    ]
    lines.extend(f"  - {name}: {dtype}" for name, dtype in profile.columns)

    if profile.sample_rows:
        lines.append("")
        lines.append(f"First {len(profile.sample_rows)} row(s) of the table:")
        lines.append("  " + " | ".join(profile.sample_columns))
        lines.extend("  " + " | ".join(row) for row in profile.sample_rows)

    lines.append("")
    return "\n".join(lines)


def build_sql_prompt(question: str, schema: str, profile: Optional[Any] = None) -> str:
    """Render the schema-to-SQL prompt.

    Args:
        question: The user's question.
        schema: The embedded schema description for the table.
        profile: Optional :class:`~packages.table_query.engine.TableProfile` whose
            real DuckDB types and sample rows are appended to the schema.
    """
    return TABLE_SQL_PROMPT.format(
        schema=schema.strip(),
        profile=render_table_profile(profile),
        question=question.strip(),
    )
