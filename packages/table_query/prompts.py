"""Prompt for turning a question plus a table schema into one SQL query.

Kept separate from the tuned RAG prompts in
``packages/generation/strategies/generation.py``, which are hash-pinned by
``tests/unit/test_prompt_integrity.py`` and must not be disturbed.
"""

from __future__ import annotations

# The relation name is fixed by the engine so the prompt, the guard and the
# registered relation cannot disagree.
TABLE_SQL_PROMPT = """You translate a question into exactly one DuckDB SQL query.

The data is a single table registered as `tbl`. Its schema:

{schema}

Rules:
- Emit ONE SELECT statement and nothing else. No prose, no explanation, no
  markdown fences, no trailing semicolon.
- Query only `tbl`. Never reference another table, file, or path.
- Numeric columns had currency symbols and separators stripped. Where a column
  `x` has a companion `x_raw`, `x` is the number and `x_raw` is the original text
  including any units. Aggregate and compare on `x`; quote `x_raw` when the exact
  wording matters.
- Prefer returning the few rows that answer the question over the whole table.
- For a superlative ("highest", "cheapest") use ORDER BY with LIMIT.
- For "how many", "total", "average" use COUNT/SUM/AVG.
- Text matching should be case-insensitive and tolerant of partial values:
  prefer `lower(col) LIKE '%value%'` over strict equality.
- If the question cannot be answered from these columns, return exactly:
  SELECT 'unanswerable' AS note

Question: {question}

SQL:"""


def build_sql_prompt(question: str, schema: str) -> str:
    """Render the schema-to-SQL prompt."""
    return TABLE_SQL_PROMPT.format(schema=schema.strip(), question=question.strip())
