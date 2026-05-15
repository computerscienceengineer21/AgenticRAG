"""
Privacy and data redaction layer.

All span attribute values pass through the Redactor before being written
to traces.  This ensures PII and sensitive fields are never accidentally
exported to Phoenix or any other backend.

Design:
  - Redactor is injected into ObservabilityManager — never instantiated inline.
  - Policy is driven by PrivacyConfig (YAML-configurable).
  - Redaction is synchronous and cheap (no I/O).
  - Redaction failures are silent — the original value is dropped rather
    than crashing the pipeline.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, Optional

import structlog

from packages.observability.config import PrivacyConfig, RedactionPolicy

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# PII detection patterns
# ---------------------------------------------------------------------------

_PII_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),  # email
    re.compile(r"\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b"),                      # SSN
    re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),  # phone
    re.compile(r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13})\b"),  # credit card
]

_REDACTED_PLACEHOLDER = "[REDACTED]"


class Redactor:
    """
    Applies privacy policy to span attribute values.

    Usage::

        redactor = Redactor(config.privacy)
        safe_value = redactor.redact("api_key", "sk-abc123")
        # → "[REDACTED]"
    """

    def __init__(self, config: PrivacyConfig) -> None:
        self._config = config
        self._sensitive_lower = {f.lower() for f in config.sensitive_fields}

    def redact(self, key: str, value: Any) -> Any:
        """
        Apply redaction policy to a single attribute value.

        Args:
            key:   Attribute key (used to detect sensitive field names).
            value: Attribute value to potentially redact.

        Returns:
            Safe value (may be original, masked, hashed, or None).
        """
        if self._config.redaction_policy == RedactionPolicy.NONE:
            return self._truncate(value)

        # Check if the key itself is sensitive
        if self._is_sensitive_key(key):
            return self._apply_policy(value)

        # Check string values for PII patterns
        if isinstance(value, str) and self._config.pii_patterns_enabled:
            if self._contains_pii(value):
                return self._apply_policy(value)

        return self._truncate(value)

    def redact_dict(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply redaction to all values in a dict.

        Args:
            data: Dictionary of attribute key-value pairs.

        Returns:
            New dict with redacted values.
        """
        return {k: self.redact(k, v) for k, v in data.items()}

    def _is_sensitive_key(self, key: str) -> bool:
        """Check if the key name indicates a sensitive field."""
        key_lower = key.lower()
        return any(sensitive in key_lower for sensitive in self._sensitive_lower)

    def _contains_pii(self, value: str) -> bool:
        """Check if a string value contains PII patterns."""
        for pattern in _PII_PATTERNS:
            if pattern.search(value):
                return True
        return False

    def _apply_policy(self, value: Any) -> Any:
        """Apply the configured redaction policy to a value."""
        policy = self._config.redaction_policy

        if policy == RedactionPolicy.MASK:
            return _REDACTED_PLACEHOLDER

        if policy == RedactionPolicy.HASH:
            try:
                return hashlib.sha256(str(value).encode()).hexdigest()[:16]
            except Exception:
                return _REDACTED_PLACEHOLDER

        if policy == RedactionPolicy.DROP:
            return None

        return _REDACTED_PLACEHOLDER

    def _truncate(self, value: Any) -> Any:
        """Truncate long string values to max_string_length."""
        max_len = self._config.max_string_length
        if max_len > 0 and isinstance(value, str) and len(value) > max_len:
            return value[:max_len] + "…[truncated]"
        return value
