"""
Jinja2-based prompt renderer.

Renders prompt templates with context variables, supporting:
  - Domain context injection
  - Ontology term injection
  - Conversation history injection
  - Retrieval policy injection
  - Few-shot example injection
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import structlog
from jinja2 import Environment, StrictUndefined, TemplateError, Undefined

logger = structlog.get_logger(__name__)


class PromptRenderer:
    """
    Renders Jinja2 prompt templates with variable substitution.

    Usage::

        renderer = PromptRenderer()
        prompt = renderer.render(
            template=registry.get("query_rewrite"),
            variables={"query": "...", "max_queries": 3},
        )
    """

    def __init__(self, strict: bool = False) -> None:
        """
        Args:
            strict: If True, raise on undefined variables (good for tests).
                    If False, undefined variables render as empty string.
        """
        undefined_cls: type[Undefined] = StrictUndefined if strict else Undefined
        self._env = Environment(
            undefined=undefined_cls,
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        # Add tojson filter for metadata rendering
        import json
        self._env.filters["tojson"] = lambda v: json.dumps(v, default=str)

    def render(
        self,
        template: str,
        variables: Dict[str, Any],
        domain_context: Optional[str] = None,
        ontology_terms: Optional[list[str]] = None,
    ) -> str:
        """
        Render a prompt template.

        Args:
            template:       Jinja2 template string.
            variables:      Template variables.
            domain_context: Optional domain description injected as
                            ``{{ domain_context }}``.
            ontology_terms: Optional list of domain terms injected as
                            ``{{ ontology_terms }}``.

        Returns:
            Rendered prompt string.

        Raises:
            TemplateError: If rendering fails (strict mode only).
        """
        ctx: Dict[str, Any] = dict(variables)
        if domain_context is not None:
            ctx.setdefault("domain_context", domain_context)
        if ontology_terms is not None:
            ctx.setdefault("ontology_terms", ontology_terms)

        try:
            tmpl = self._env.from_string(template)
            rendered = tmpl.render(**ctx)
            logger.debug("prompt_rendered", template_len=len(template), output_len=len(rendered))
            return rendered
        except TemplateError as exc:
            logger.error("prompt_render_failed", error=str(exc))
            raise
