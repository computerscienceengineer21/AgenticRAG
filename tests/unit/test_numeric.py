"""Money parsing, unit handling and deterministic arithmetic.

These exist because the language model was doing the arithmetic and getting it wrong:
it would extract the right figures, cite them correctly, and then state a wrong total.
Everything here is the replacement for that — so a failure means a wrong number reaches
a user, not merely a formatting change.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from packages.numeric.evaluate import evaluate
from packages.numeric.quantity import (
    IncompatibleUnits,
    Quantity,
    detect_header_unit,
    format_quantity,
    parse_quantity,
)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected_base",
    [
        ("₹1,50,000", Decimal("150000")),      # Indian grouping
        ("Rs 10,000", Decimal("10000")),
        ("1,077.68", Decimal("1077.68")),      # Western grouping
        ("2.5 lakh", Decimal("250000")),
        ("₹15 crore", Decimal("150000000")),
        ("3 million", Decimal("3000000")),
        ("1.5 billion", Decimal("1500000000")),
        ("(1,234)", Decimal("-1234")),         # accounting negative
        ("-500", Decimal("-500")),
        ("972.55", Decimal("972.55")),
    ],
)
def test_written_amounts_parse_to_their_true_value(text: str, expected_base: Decimal):
    quantity = parse_quantity(text)
    assert quantity is not None, f"{text!r} failed to parse"
    assert quantity.base_value() == expected_base


def test_percentages_are_kept_distinct_from_money():
    percent = parse_quantity("12.5%")
    assert percent is not None
    assert percent.is_percent
    assert percent.currency is None


def test_currency_is_captured_when_written():
    assert parse_quantity("₹1,000").currency == "INR"
    assert parse_quantity("Rs 1,000").currency == "INR"
    assert parse_quantity("$1,000").currency == "USD"


@pytest.mark.parametrize(
    "text",
    [
        "Rs 2/1000",                        # a ratio, not one amount
        "2*",                               # a footnote marker
        "Rs.300 For Gramin - Rs.150",       # two amounts and prose
        "abc",
        "",
        "   ",
    ],
)
def test_ambiguous_text_does_not_parse(text: str):
    """Returning one of several numbers would be worse than returning nothing."""
    assert parse_quantity(text) is None


def test_a_unit_from_a_header_applies_to_a_bare_figure():
    quantity = parse_quantity("972.55", default_unit="billion", default_currency="INR")
    assert quantity.base_value() == Decimal("972550000000")


@pytest.mark.parametrize(
    "header,expected",
    [
        ("₹ in billion, except percentages", "billion"),
        ("Amount (crore)", "crore"),
        ("Rs. in lakhs", "lakh"),
        ("Name of Director", None),
        ("", None),
    ],
)
def test_units_declared_in_headers_are_detected(header: str, expected):
    assert detect_header_unit(header) == expected


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def test_amounts_render_with_indian_grouping():
    assert format_quantity(Quantity(Decimal("107768"), currency="INR")) == "₹1,07,768"
    assert format_quantity(Quantity(Decimal("523500"), currency="INR")) == "₹5,23,500"


def test_units_survive_formatting():
    q = Quantity(Decimal("1077.68"), "crore", "INR")
    assert format_quantity(q) == "₹1,077.68 crore"


def test_percentages_render_as_percentages():
    assert format_quantity(Quantity(Decimal("10.81"), is_percent=True)) == "10.81%"


# ---------------------------------------------------------------------------
# Arithmetic — the reason this package exists
# ---------------------------------------------------------------------------


def test_money_sums_are_exact():
    """float64 gives 0.6000000000000001 here, which breaks any equality check."""
    result = evaluate("total", [parse_quantity(v) for v in ("0.1", "0.2", "0.3")])
    assert result.ok
    assert result.result.value == Decimal("0.6")


def test_the_reported_failure_totalling_cheque_amounts():
    amounts = ["₹1,50,000", "₹2,75,000", "₹98,500"]
    result = evaluate("total", [parse_quantity(a) for a in amounts])
    assert result.ok
    assert result.result.base_value() == Decimal("523500")
    assert result.rendered() == "₹5,23,500"


def test_mixed_indian_and_western_scales_normalise():
    result = evaluate("total", [parse_quantity("2 billion"), parse_quantity("5 crore")])
    assert result.ok
    assert result.result.base_value() == Decimal("2050000000")


def test_adding_money_to_a_percentage_is_refused():
    """A plausible wrong number is worse than an error."""
    result = evaluate("add", [parse_quantity("₹5 crore"), parse_quantity("12.5%")])
    assert not result.ok
    assert "cannot combine" in result.error


def test_adding_two_currencies_is_refused():
    result = evaluate("add", [parse_quantity("$100"), parse_quantity("₹100")])
    assert not result.ok


def test_incompatible_units_raise_at_the_quantity_level():
    with pytest.raises(IncompatibleUnits):
        parse_quantity("₹5 crore").require_compatible(parse_quantity("12.5%"))


@pytest.mark.parametrize(
    "operation,values,expected",
    [
        ("add", ["10", "20"], Decimal("30")),
        ("subtract", ["30", "10"], Decimal("20")),
        ("difference", ["10", "30"], Decimal("20")),   # absolute
        ("average", ["10", "20", "30"], Decimal("20")),
        ("min", ["30", "10", "20"], Decimal("10")),
        ("max", ["30", "10", "20"], Decimal("30")),
        ("count", ["1", "2", "3"], Decimal("3")),
        ("multiply", ["4", "5"], Decimal("20")),
        ("divide", ["10", "4"], Decimal("2.5")),
    ],
)
def test_operations(operation: str, values, expected: Decimal):
    result = evaluate(operation, [parse_quantity(v) for v in values])
    assert result.ok, result.error
    assert result.result.base_value() == expected


def test_percent_change_matches_the_figure_the_document_states():
    """The ICICI table reports 10.8% for this pair; the computation must agree."""
    result = evaluate(
        "percent_change", [parse_quantity("972.55"), parse_quantity("1,077.68")]
    )
    assert result.ok
    assert result.result.is_percent
    assert round(result.result.value, 1) == Decimal("10.8")


def test_percent_of_computes_a_share():
    result = evaluate("percent_of", [parse_quantity("423.72"), parse_quantity("1,077.68")])
    assert result.ok
    assert round(result.result.value, 1) == Decimal("39.3")


def test_division_by_zero_is_reported_not_raised():
    result = evaluate("divide", [parse_quantity("10"), parse_quantity("0")])
    assert not result.ok
    assert "zero" in result.error


def test_an_unknown_operation_is_rejected():
    result = evaluate("obliterate", [parse_quantity("1")])
    assert not result.ok
    assert "unsupported" in result.error


def test_no_operands_is_rejected():
    assert not evaluate("total", []).ok


def test_the_working_names_every_input():
    """The working is shown to the user, so it must account for each figure."""
    result = evaluate("total", [parse_quantity("₹100"), parse_quantity("₹250")])
    assert "100" in result.working and "250" in result.working
    assert result.inputs == ["INR 100", "INR 250"]


# ---------------------------------------------------------------------------
# Unit-aware headers — the highest-risk correctness case in this corpus
# ---------------------------------------------------------------------------


def test_a_scale_in_the_stub_header_applies_to_the_numeric_columns():
    """Report tables declare the scale once, in the top-left cell.

    "₹ in billion, except percentages" labels the row-name column, but describes the
    figures beside it. Read per-column, the scale would be attached to the labels and
    the money would stay unscaled.
    """
    from packages.table_query.artifacts import column_units

    header = ["₹ in billion, except percentages", "Fiscal 2024", "Fiscal 2025"]
    units = column_units(header, caption=None)
    assert units["Fiscal 2024"] == "billion"
    assert units["Fiscal 2025"] == "billion"


def test_a_percentage_never_takes_a_monetary_scale():
    """The header says "except percentages" — 10.8% must not become 10.8 billion."""
    quantity = parse_quantity("10.8%", default_unit="billion")
    assert quantity.is_percent
    assert quantity.base_value() == Decimal("10.8")


def test_money_columns_are_scaled_and_percent_columns_are_not():
    from packages.table_query.artifacts import build_frame

    header = ["₹ in billion, except percentages", "Fiscal 2025", "% change"]
    rows = [["Net interest income", "1,077.68", "10.8%"]]
    frame = build_frame(header, rows, caption=None)
    assert frame["fiscal_2025"][0] == Decimal("1077680000000.00")
    assert frame["change"][0] == Decimal("10.8")


def test_table_money_sums_exactly_through_duckdb():
    """The artifact stores Decimal, so a SUM is not off in the last place."""
    import duckdb

    from packages.table_query.artifacts import build_frame

    frame = build_frame(["amt"], [["0.1"], ["0.2"], ["0.3"]])
    con = duckdb.connect(":memory:")
    try:
        con.execute("SET enable_external_access=false")
        con.register("t", frame)
        assert con.execute("SELECT SUM(amt) FROM t").fetchone()[0] == Decimal("0.6")
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------


def test_line_items_that_agree_with_the_total_are_balanced():
    from packages.numeric.reconcile import reconcile_column

    result = reconcile_column(["₹1,50,000", "₹2,75,000", "₹98,500"], "₹5,23,500")
    assert result.balanced
    assert result.item_count == 3


def test_a_missing_line_item_is_reported_with_the_gap():
    """This is how a row lost during extraction surfaces instead of skewing an answer."""
    from packages.numeric.reconcile import reconcile_column

    result = reconcile_column(["₹1,50,000", "₹2,75,000"], "₹5,23,500")
    assert not result.balanced
    assert result.difference.base_value() == Decimal("-98500")


def test_unreadable_cells_are_reported_rather_than_silently_dropped():
    from packages.numeric.reconcile import reconcile_column

    result = reconcile_column(["₹1,50,000", "Rs 2/1000"], "₹1,50,000")
    assert result.skipped == ["Rs 2/1000"]


def test_reconciliation_respects_scale():
    from packages.numeric.reconcile import reconcile_column

    result = reconcile_column(
        ["972.55", "391.33"], "1,363.88", unit="billion", currency="INR"
    )
    assert result.balanced


def test_reconciling_incompatible_units_is_an_error_not_a_verdict():
    from packages.numeric.reconcile import reconcile

    result = reconcile([parse_quantity("12%")], parse_quantity("₹100"))
    assert not result.balanced
    assert "cannot be compared" in result.error


def test_no_line_items_is_an_error_not_a_zero_total():
    from packages.numeric.reconcile import reconcile

    assert reconcile([], parse_quantity("₹100")).error
