"""Regression guard: the existing RAG prompts must not change.

These prompts are tuned and answer quality depends on their exact wording. The
deep research agent was added alongside them with its own separate prompts
(``packages/deep_research/prompts.py``) precisely so these could stay untouched.

If a test here fails, the prompt was edited. That is only correct if the change
was deliberate — in which case update the expected hash in the same commit and
say so in the message. Do not update a hash to make a red test go green.
"""

from __future__ import annotations

import hashlib

import pytest

from packages.generation.strategies.generation import (
    _RESPONSE_STYLE_INSTRUCTIONS,
    _SYMBOL_PRESERVATION_INSTRUCTION,
    CitationGeneration,
    StandardGeneration,
    StructuredGeneration,
)
from packages.orchestration.planner import QUERY_SIGNAL_PROMPT

# Fixed inputs so the rendered prompt is deterministic.
_QUERY = "What is the revenue change?"
_CONTEXT_BLOCK = "[c-1] Revenue was 12.5"
_CONVERSATION_BLOCK = "user: hi"

# Updated deliberately: an "answer the question that was asked" rule was added to all
# three prompts. A filtered question ("who chaired two or more committees") was being
# answered with every item found, including those that failed the condition — a wrong
# answer, not a verbose one. See _ANSWER_SCOPE_INSTRUCTION.
_EXPECTED_PROMPT_HASHES = {
    "StandardGeneration": "a3addc725c08840b202fb5418d68f92ae97b3ba854df77cd036ef2a6c4786676",
    "StructuredGeneration": "9cfa3010b91b6fdeff95aaee24e12deaf5720b15788a7fce87325c822139bf23",
    "CitationGeneration": "a8772dd05dac670c67cb7b906c5bc963edc55a728d4ca4b1141ab78291858029",
}

_EXPECTED_CONSTANT_HASHES = {
    "symbol_preservation": ("fdcab0f553a0e84a3b4b692d29cb0b047fb9e59f25e3520ad5097d0199bb2b39"),
    "style_concise": "714cc421e48c33677e0ac23063814a03a9322b31ecce87dea4c037cd61143f26",
    "style_comprehensive": ("f30ee1cc7d625bc7901f959e2861bfb0705039198791faf1e43a3bb1da12d893"),
    "style_genz": "850617f7c69d9aa01c7e1ecb3a66491eb80509b4340e6414c91a29fc4106290a",
    "query_signal": "3e3b0a3cc16ee0a85497474046e94a92f255c0fecb6e5fd2a6f00a178336ec65",
}

_STRATEGIES = {
    "StandardGeneration": StandardGeneration,
    "StructuredGeneration": StructuredGeneration,
    "CitationGeneration": CitationGeneration,
}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("name", sorted(_EXPECTED_PROMPT_HASHES))
def test_generation_prompt_is_unchanged(name: str):
    strategy = _STRATEGIES[name](config={})
    rendered = strategy._build_prompt(_QUERY, _CONTEXT_BLOCK, _CONVERSATION_BLOCK)
    assert (
        _sha256(rendered) == _EXPECTED_PROMPT_HASHES[name]
    ), f"{name}._build_prompt output changed. See this module's docstring."


def test_prompt_constants_are_unchanged():
    actual = {
        "symbol_preservation": _sha256(_SYMBOL_PRESERVATION_INSTRUCTION),
        "style_concise": _sha256(_RESPONSE_STYLE_INSTRUCTIONS["concise"]),
        "style_comprehensive": _sha256(_RESPONSE_STYLE_INSTRUCTIONS["comprehensive"]),
        "style_genz": _sha256(_RESPONSE_STYLE_INSTRUCTIONS["genz"]),
        "query_signal": _sha256(QUERY_SIGNAL_PROMPT),
    }
    assert actual == _EXPECTED_CONSTANT_HASHES


def test_genz_style_keeps_the_grounding_contract():
    """The casual register must not license drift from the sources."""
    genz = _RESPONSE_STYLE_INSTRUCTIONS["genz"].lower()

    # Facts are fixed; only the voice changes.
    assert "never change the substance" in genz
    assert "exactly as the sources state them" in genz
    # A gap in the context must still be reported as a gap.
    assert "does not cover the question" in genz


def test_deep_research_does_not_reuse_the_generation_prompts():
    """The deep path must answer with its own prompt, not a wrapped existing one."""
    from packages.deep_research import prompts as deep_prompts

    structured = StructuredGeneration(config={})
    existing = structured._build_prompt(_QUERY, _CONTEXT_BLOCK, _CONVERSATION_BLOCK)

    for prompt in (
        deep_prompts.DEEP_PLAN_PROMPT,
        deep_prompts.DEEP_REFLECT_PROMPT,
        deep_prompts.DEEP_SYNTHESIS_PROMPT,
    ):
        assert prompt != existing

    # The synthesis prompt must license derivation — that is its whole purpose,
    # and it is exactly what the existing grounded prompts forbid.
    assert "derive" in deep_prompts.DEEP_SYNTHESIS_PROMPT.lower()
    assert "do not use outside knowledge" in deep_prompts.DEEP_SYNTHESIS_PROMPT.lower()


def test_every_answering_prompt_scopes_the_answer_to_the_question():
    """A filtered question answered without its filter is wrong, not verbose.

    "Who chaired two or more committees?" was returning everyone found chairing
    anything, with the one-committee names presented as supporting context.
    """
    from packages.deep_research import prompts as deep_prompts

    # Prompts are hand-wrapped, so compare against whitespace-normalised text rather
    # than tying the assertion to where the lines happen to break.
    def flat(text: str) -> str:
        return " ".join(text.split())

    for name, cls in _STRATEGIES.items():
        rendered = flat(
            cls(config={})._build_prompt(_QUERY, _CONTEXT_BLOCK, _CONVERSATION_BLOCK)
        )
        assert "only items that satisfy it" in rendered, f"{name} lost the scope rule"
        assert "insufficient and then answer anyway" in rendered, name

    synthesis = flat(deep_prompts.DEEP_SYNTHESIS_PROMPT)
    assert "only items that satisfy it" in synthesis
    assert "how many qualify" in synthesis
    assert "insufficient and then answer anyway" in synthesis
