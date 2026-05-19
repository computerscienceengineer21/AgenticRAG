"""
Unit tests for the Privacy Redactor.
"""

from packages.observability.config import PrivacyConfig, RedactionPolicy
from packages.observability.privacy import Redactor


def test_redact_sensitive_key():
    config = PrivacyConfig(
        redaction_policy=RedactionPolicy.MASK,
        sensitive_fields=["api_key"]
    )
    redactor = Redactor(config)
    
    assert redactor.redact("api_key", "sk-12345") == "[REDACTED]"
    assert redactor.redact("user_query", "hello") == "hello"


def test_redact_pii_pattern():
    config = PrivacyConfig(
        redaction_policy=RedactionPolicy.MASK,
        pii_patterns_enabled=True
    )
    redactor = Redactor(config)
    
    # Test email redaction
    assert redactor.redact("msg", "Contact me at test@example.com") == "[REDACTED]"


def test_redaction_policy_hash():
    config = PrivacyConfig(
        redaction_policy=RedactionPolicy.HASH,
        sensitive_fields=["token"]
    )
    redactor = Redactor(config)
    
    val = redactor.redact("token", "secret")
    assert val != "secret"
    assert val != "[REDACTED]"
    assert len(val) == 16


def test_truncation():
    config = PrivacyConfig(
        max_string_length=10
    )
    redactor = Redactor(config)
    
    assert redactor.redact("long", "this is a very long string") == "this is a …[truncated]"
