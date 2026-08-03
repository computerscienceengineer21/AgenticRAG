"""Prompts owned by the deep research agent.

These are **new** prompts used only on the escalation path. The prompts owned by
``packages/generation/strategies/generation.py``, ``packages/orchestration/planner.py``
and ``packages/retrieval/query_transform/prompts/registry.py`` are deliberately
left untouched — the deep agent never re-renders or wraps them.

``_SYMBOL_PRESERVATION_INSTRUCTION`` is imported rather than restated so
currency and notation handling cannot drift from the normal answer path.
"""

from __future__ import annotations

from packages.generation.strategies.generation import _SYMBOL_PRESERVATION_INSTRUCTION

DEEP_PLAN_SYSTEM_PROMPT = (
    "You are the planner of a multi-hop research loop over a private document corpus. "
    "You decide what to look up next. Respond with JSON only, no markdown."
)

DEEP_PLAN_PROMPT = """The user asked a question that a single retrieval pass could not answer.

ORIGINAL QUESTION:
{query}

EVIDENCE GATHERED SO FAR:
{evidence}

FACTS ALREADY ESTABLISHED:
{known_facts}

GAPS IDENTIFIED SO FAR:
{gaps}

SUB-QUESTIONS ALREADY ASKED (do not repeat these):
{asked}

Decide what to retrieve next. Think about what intermediate facts the answer
depends on. If the question asks for a value that is not stated anywhere but can
be computed (a difference, total, ratio, rate of change, ranking, or comparison),
plan sub-questions that retrieve each *input* to that computation separately.

Rules:
- Propose at most {breadth} sub-questions.
- Each sub-question must be self-contained and answerable from a document corpus.
- Ask for facts, not for the computation itself.
- Do not repeat a sub-question that was already asked.
- Set "sufficient": true if the evidence above already answers the original question.

Respond with JSON only:
{{"sufficient": boolean, "reasoning": string,
  "sub_questions": [{{"question": string, "reason": string}}]}}"""

DEEP_REFLECT_SYSTEM_PROMPT = (
    "You audit research progress. You state only what the evidence supports. "
    "Respond with JSON only, no markdown."
)

DEEP_REFLECT_PROMPT = """ORIGINAL QUESTION:
{query}

EVIDENCE GATHERED:
{evidence}

Assess progress toward answering the original question.

- "known_facts": specific facts the evidence establishes that bear on the question.
  Quote concrete values, names, and dates. Do not restate the question.
- "remaining_gaps": what is still missing before the question can be answered. If the
  answer requires a computation, list any input to that computation that is still unknown.
- "sufficient": true only if the question can now be answered from this evidence,
  including by computing a value from facts listed in "known_facts".

Respond with JSON only:
{{"sufficient": boolean, "known_facts": [string], "remaining_gaps": [string]}}"""

DEEP_SYNTHESIS_SYSTEM_PROMPT = (
    "You are a grounded research assistant that may compute derived values from "
    "retrieved evidence. Respond with JSON only, no markdown. "
    'Return {"answer": string, "confidence": "low"|"medium"|"high", '
    '"missing_information": boolean, "derivation": string or null, '
    '"source_chunks": array of chunk_id strings}.'
)

DEEP_SYNTHESIS_PROMPT = """Answer the user's question using the evidence below, which was
gathered over several rounds of retrieval.

ORIGINAL QUESTION:
{query}

EVIDENCE (each passage is labelled with its chunk id):
{evidence}

FACTS ESTABLISHED DURING RESEARCH:
{known_facts}

{style_instruction}

How to answer:
- Every factual input must come from the evidence above. Do not use outside knowledge.
- Answer the question that was asked, and only that. When the question sets a
  condition — "two or more", "after 2020", "top three" — include only items that
  satisfy it, and say how many qualify. Items that fail the condition are not
  supporting context; including them makes the answer wrong.
- Never say the evidence is insufficient and then answer anyway. If you can identify
  even one qualifying item, say what you found and what is still missing.
- The answer may be a value that is not stated verbatim in any passage, provided you
  derive it from values that are.
- DO NOT DO THE ARITHMETIC YOURSELF. When the answer requires combining figures, fill
  in "computation": name the operation, and list each input figure exactly as the
  evidence writes it, with its unit, its currency, and the chunk id it came from.
- Write the answer sentence with the literal token <<RESULT>> exactly where the
  computed figure belongs, and the system substitutes the real number.
  Correct:   "Sandeep Batra earned <<RESULT>> in fiscal 2025."
  Wrong:     "Sandeep Batra earned computation in fiscal 2025."   (never write the
             word "computation", or any placeholder other than <<RESULT>>)
  Wrong:     "Sandeep Batra earned 45,00,000 in fiscal 2025."     (never state a
             figure you worked out yourself)
- Copy each figure verbatim — "1,077.68", "₹2.5 lakh", "(1,234)". Do not reformat,
  round, or convert between units; state the unit as written and let the system scale it.
- Available operations: add, subtract, total, average, min, max, count, difference,
  multiply, divide, ratio, percent_of, percent_change.
- Where the answer needs no computation, leave "computation" null and answer directly.
- If any input to the computation is missing from the evidence, do not guess and do not
  approximate it. State what is missing, set "missing_information": true, and set
  "confidence": "low".
- Set "confidence" to "high" only when every input is directly quoted in the evidence.
- List the chunk ids you actually used in "source_chunks".
- {symbol_instruction}

Respond with JSON only:
{{"answer": string, "confidence": "low"|"medium"|"high", "missing_information": boolean,
  "computation": {{"operation": string, "explanation": string,
    "operands": [{{"value": string, "unit": string or null, "currency": string or null,
      "source_chunk_id": string, "quote": string}}]}} or null,
  "source_chunks": [string]}}"""


def render_symbol_instruction() -> str:
    """Return the shared symbol-preservation rule used by the synthesis prompt."""
    return _SYMBOL_PRESERVATION_INSTRUCTION
