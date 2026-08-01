"""Money and quantities that survive arithmetic.

Two failure modes this exists to prevent.

**Binary floating point.** ``0.1 + 0.2 + 0.3`` is ``0.6000000000000001`` in float64,
so a column of amounts summed as floats is wrong in the last place and a comparison
against a stated total fails for no visible reason. Every value here is a
:class:`~decimal.Decimal`.

**Silent unit mixing.** A bank report writes ``₹ in billion`` in one table header and
``crore`` in another. The cell ``972.55`` means 972.55 *billion*; added to a figure in
crore it produces a number that looks fine and is off by two orders of magnitude. A
quantity therefore carries its unit, and combining incompatible ones raises instead of
returning something plausible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Dict, Optional

# Scale multipliers. Indian units are the reason this module exists — a corpus of
# Indian bank filings mixes lakh/crore with million/billion freely.
_SCALES: Dict[str, Decimal] = {
    "": Decimal(1),
    "unit": Decimal(1),
    "hundred": Decimal(100),
    "thousand": Decimal(1_000),
    "k": Decimal(1_000),
    "lakh": Decimal(100_000),
    "lac": Decimal(100_000),
    "lakhs": Decimal(100_000),
    "million": Decimal(1_000_000),
    "mn": Decimal(1_000_000),
    "m": Decimal(1_000_000),
    "crore": Decimal(10_000_000),
    "crores": Decimal(10_000_000),
    "cr": Decimal(10_000_000),
    "billion": Decimal(1_000_000_000),
    "bn": Decimal(1_000_000_000),
    "trillion": Decimal(1_000_000_000_000),
}

_CURRENCY_SYMBOLS = {"₹": "INR", "$": "USD", "€": "EUR", "£": "GBP"}
_CURRENCY_WORDS = {
    "rs": "INR", "rs.": "INR", "inr": "INR", "rupees": "INR",
    "usd": "USD", "dollars": "USD", "eur": "EUR", "gbp": "GBP", "aed": "AED",
}

# A bare number, optionally signed, with thousands separators in either the Western
# (1,234,567) or Indian (12,34,567) grouping. Grouping is not validated — the commas
# are simply removed — because documents are inconsistent about it.
_NUMBER_RE = re.compile(r"^[+-]?\d[\d,]*(?:\.\d+)?$")

_SCALE_ALTERNATION = "|".join(sorted((k for k in _SCALES if k), key=len, reverse=True))
_SCALE_RE = re.compile(rf"\b({_SCALE_ALTERNATION})\b\.?$", re.IGNORECASE)

# "₹ in billion", "Amount (crore)", "Rs. in lakhs" — a unit declared once in a caption
# or column header and then implied by every cell beneath it.
_HEADER_UNIT_RE = re.compile(
    rf"(?:in|\()\s*({_SCALE_ALTERNATION})s?\b", re.IGNORECASE
)


class IncompatibleUnits(ValueError):
    """Raised when two quantities cannot be meaningfully combined."""


@dataclass(frozen=True)
class Quantity:
    """A number that knows its scale and currency.

    ``value`` is always expressed *at the stated unit*, not normalised — ``2.5`` with
    unit ``crore`` stays 2.5, and :meth:`base_value` gives 25,000,000. Keeping the
    original form means a result can be rendered the way the document wrote it.
    """

    value: Decimal
    unit: str = ""
    currency: Optional[str] = None
    is_percent: bool = False

    @property
    def scale(self) -> Decimal:
        return _SCALES.get(self.unit.lower(), Decimal(1))

    def base_value(self) -> Decimal:
        """The value with its scale applied, for comparison and arithmetic."""
        return self.value * self.scale

    def compatible_with(self, other: "Quantity") -> bool:
        """Whether these two can be added or compared without changing meaning."""
        if self.is_percent != other.is_percent:
            return False
        if self.currency and other.currency and self.currency != other.currency:
            return False
        return True

    def require_compatible(self, other: "Quantity") -> None:
        if not self.compatible_with(other):
            raise IncompatibleUnits(
                f"cannot combine {self.describe()} with {other.describe()}"
            )

    def describe(self) -> str:
        """Short human description, used in error messages and working notes."""
        if self.is_percent:
            return f"{self.value}%"
        parts = [self.currency or "", f"{self.value}", self.unit]
        return " ".join(p for p in parts if p).strip()

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.describe()


def detect_header_unit(text: str) -> Optional[str]:
    """Find a scale declared in a caption or column header.

    ``"₹ in billion, except percentages"`` yields ``"billion"``. Returns None when no
    unit is declared, which is the common case and must not be guessed at.
    """
    if not text:
        return None
    match = _HEADER_UNIT_RE.search(text)
    if not match:
        return None
    unit = match.group(1).lower().rstrip("s")
    return unit if unit in _SCALES else None


def parse_quantity(
    text: str, *, default_unit: str = "", default_currency: Optional[str] = None
) -> Optional[Quantity]:
    """Parse a written amount, or return None when it is not a single quantity.

    Handles ``₹1,50,000``, ``Rs 10,000``, ``2.5 lakh``, ``₹15 crore``, ``1,077.68``,
    ``12.5%`` and the accounting negative ``(1,234)``.

    Deliberately strict: anything that is not exactly one quantity — ``Rs 2/1000``,
    ``2*``, ``Rs.300 For Gramin locations - Rs.150`` — returns None rather than
    silently yielding one of the numbers it contains.

    Args:
        text: The written value.
        default_unit: Scale implied by a header, applied when the value states none.
        default_currency: Currency implied by a header.
    """
    if text is None:
        return None
    raw = str(text).strip()
    if not raw:
        return None

    # Accounting negative: (1,234) means -1234.
    negative = False
    if raw.startswith("(") and raw.endswith(")"):
        negative = True
        raw = raw[1:-1].strip()

    currency = default_currency
    for symbol, code in _CURRENCY_SYMBOLS.items():
        if symbol in raw:
            currency = code
            raw = raw.replace(symbol, " ")
    raw = raw.strip()

    lowered = raw.lower()
    for word, code in _CURRENCY_WORDS.items():
        if lowered.startswith(word + " ") or lowered == word:
            currency = code
            raw = raw[len(word):].strip()
            break
        if lowered.startswith(word) and len(raw) > len(word) and raw[len(word)].isdigit():
            currency = code
            raw = raw[len(word):].strip()
            break

    is_percent = False
    if raw.endswith("%"):
        is_percent = True
        raw = raw[:-1].strip()

    unit = default_unit
    scale_match = _SCALE_RE.search(raw)
    if scale_match:
        unit = scale_match.group(1).lower().rstrip(".")
        raw = raw[: scale_match.start()].strip()

    raw = raw.replace(" ", "")
    if not _NUMBER_RE.match(raw):
        return None

    try:
        value = Decimal(raw.replace(",", ""))
    except InvalidOperation:
        return None

    if negative:
        value = -value

    # A percentage never carries a monetary scale. Without this, a table headed
    # "₹ in billion, except percentages" would scale its % column too, turning
    # 10.8% into 10,800,000,000 — the header says "except percentages" precisely
    # because this is the mistake a reader is expected not to make.
    if is_percent:
        unit = ""

    return Quantity(
        value=value,
        unit=unit if unit in _SCALES else "",
        currency=None if is_percent else currency,
        is_percent=is_percent,
    )


def to_common_unit(*quantities: Quantity) -> tuple[Decimal, ...]:
    """Return every quantity's base value, after checking they can be combined."""
    if not quantities:
        return ()
    first = quantities[0]
    for other in quantities[1:]:
        first.require_compatible(other)
    return tuple(q.base_value() for q in quantities)


def _indian_group(digits: str) -> str:
    """Group digits the Indian way: last three, then pairs (12,34,567)."""
    if len(digits) <= 3:
        return digits
    head, tail = digits[:-3], digits[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts + [tail])


def format_quantity(
    quantity: Quantity, *, indian: bool = True, max_decimals: int = 2
) -> str:
    """Render a quantity the way a document would write it.

    Indian grouping by default, since that is what this corpus uses; a computed figure
    that reads ``1,07,768`` sits alongside the source text rather than against it.
    """
    if quantity.is_percent:
        return f"{_trim(quantity.value, max_decimals)}%"

    number = _trim(quantity.value, max_decimals)
    negative = number.startswith("-")
    number = number.lstrip("-")
    whole, _, fraction = number.partition(".")
    grouped = _indian_group(whole) if indian else f"{int(whole):,}"
    rendered = grouped + (f".{fraction}" if fraction else "")

    prefix = "₹" if quantity.currency == "INR" else ""
    if not prefix and quantity.currency:
        prefix = quantity.currency + " "
    out = f"{prefix}{rendered}"
    if quantity.unit:
        out = f"{out} {quantity.unit}"
    return f"-{out}" if negative else out


def _trim(value: Decimal, max_decimals: int) -> str:
    """String form with trailing zeros removed, capped at ``max_decimals``."""
    quantized = round(value, max_decimals)
    text = format(quantized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"
