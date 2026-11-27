import pytest

from filingsqa.rag.query_analysis import detect_tickers


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What was NVIDIA's revenue in fiscal 2025?", ["NVDA"]),
        ("What was nvda revenue?", ["NVDA"]),
        ("How is $TSLA doing?", ["TSLA"]),
        ("Which had higher net income, MSFT or Apple?", ["MSFT", "AAPL"]),
        ("Compare J.P. Morgan and Tesla", ["JPM", "TSLA"]),
        ("JPMorgan Chase net interest income", ["JPM"]),
        ("What was Amazon's revenue?", []),
    ],
)
def test_detects_known_companies(question, expected):
    assert detect_tickers(question) == expected


@pytest.mark.parametrize(
    "question",
    ["Do pineapple prices matter?", "What is an applet?", "TSLAX fund", "teslas in general"],
)
def test_no_false_positives_inside_other_words(question):
    assert detect_tickers(question) == []


from filingsqa.rag.query_analysis import PeriodHints, detect_period_hints  # noqa: E402


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What was NVIDIA's total revenue for fiscal year 2026?", PeriodHints((2026,), ("10-K",))),
        ("Apple revenue in FY25?", PeriodHints((2025,), ("10-K",))),
        ("Revenue for the first quarter of fiscal 2026?", PeriodHints((2026,), ("10-Q",))),
        ("What was Microsoft's most recent quarterly revenue?", PeriodHints((), ("10-Q",))),
        ("Which had higher net income in its most recent fiscal year?", PeriodHints((), ("10-K",))),
        ("What are Tesla's main risk factors?", PeriodHints((), ())),
        (
            "What was NVIDIA's total revenue in 2026?",
            PeriodHints((), ()),
        ),  # calendar wording: no hint
    ],
)
def test_period_hints(question, expected):
    assert detect_period_hints(question) == expected
