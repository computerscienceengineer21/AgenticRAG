"""Check that line items agree with a stated total.

Two things this catches, and the second is the more valuable.

The obvious one is a document that does not add up. The subtler one is an
**extraction error**: if table detection dropped a row, or a cell parsed as text and
was skipped, the remaining items no longer reach the stated total. Without a check the
system answers confidently with a number that is quietly short by one line. With one,
the discrepancy surfaces as a discrepancy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import List, Optional, Sequence

from packages.numeric.quantity import Quantity, format_quantity


@dataclass
class Reconciliation:
    """Whether a set of line items agrees with a stated total."""

    expected: Optional[Quantity]
    actual: Optional[Quantity]
    difference: Optional[Quantity] = None
    balanced: bool = False
    item_count: int = 0
    error: Optional[str] = None
    skipped: List[str] = field(default_factory=list)

    def describe(self) -> str:
        if self.error:
            return f"could not reconcile: {self.error}"
        if self.balanced:
            return (
                f"{self.item_count} line item(s) sum to the stated total "
                f"{format_quantity(self.expected)}"
            )
        return (
            f"{self.item_count} line item(s) sum to {format_quantity(self.actual)}, "
            f"but the stated total is {format_quantity(self.expected)} "
            f"(difference {format_quantity(self.difference)})"
        )


def reconcile(
    items: Sequence[Quantity],
    stated_total: Quantity,
    *,
    tolerance: Decimal = Decimal("0.01"),
) -> Reconciliation:
    """Compare the sum of ``items`` against ``stated_total``.

    Args:
        items: Parsed line items. An empty sequence is an error, not a zero total.
        stated_total: The total the document asserts.
        tolerance: Absolute difference tolerated, in base units. Small by default —
            published figures are usually rounded to the stated precision, and a
            larger drift means something is genuinely missing.

    Returns:
        A :class:`Reconciliation`. Incompatible units are reported rather than raised,
        since a caller usually wants to surface the problem, not abort.
    """
    if not items:
        return Reconciliation(
            expected=stated_total, actual=None, error="no line items supplied"
        )

    for item in items:
        if not item.compatible_with(stated_total):
            return Reconciliation(
                expected=stated_total,
                actual=None,
                item_count=len(items),
                error=(
                    f"line item {item.describe()} cannot be compared with the total "
                    f"{stated_total.describe()}"
                ),
            )

    total_base = sum((item.base_value() for item in items), Decimal(0))
    expected_base = stated_total.base_value()
    delta = total_base - expected_base

    scale = stated_total.scale
    actual = Quantity(
        value=total_base / scale if scale != 1 else total_base,
        unit=stated_total.unit,
        currency=stated_total.currency,
        is_percent=stated_total.is_percent,
    )
    difference = Quantity(
        value=delta / scale if scale != 1 else delta,
        unit=stated_total.unit,
        currency=stated_total.currency,
        is_percent=stated_total.is_percent,
    )

    return Reconciliation(
        expected=stated_total,
        actual=actual,
        difference=difference,
        balanced=abs(delta) <= tolerance,
        item_count=len(items),
    )


def reconcile_column(
    values: Sequence[str],
    stated_total: str,
    *,
    unit: str = "",
    currency: Optional[str] = None,
    tolerance: Decimal = Decimal("0.01"),
) -> Reconciliation:
    """Reconcile written values, skipping any that are not a single quantity.

    Skipped cells are reported rather than silently ignored: a column where three
    values could not be read is not a column whose total means anything.
    """
    from packages.numeric.quantity import parse_quantity

    items: List[Quantity] = []
    skipped: List[str] = []
    for value in values:
        quantity = parse_quantity(value, default_unit=unit, default_currency=currency)
        if quantity is None:
            if (value or "").strip():
                skipped.append(value)
            continue
        items.append(quantity)

    total = parse_quantity(stated_total, default_unit=unit, default_currency=currency)
    if total is None:
        return Reconciliation(
            expected=None,
            actual=None,
            item_count=len(items),
            error=f"could not read the stated total {stated_total!r}",
            skipped=skipped,
        )

    result = reconcile(items, total, tolerance=tolerance)
    result.skipped = skipped
    return result
