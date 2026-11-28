from qdrant_client import models

from filingsqa.index.qdrant_store import SearchFilter, chunk_payload, point_id
from tests.fakes import make_chunk


def test_point_id_is_stable_uuid():
    assert point_id("AAPL-x-item_7-000") == point_id("AAPL-x-item_7-000")
    assert point_id("AAPL-x-item_7-000") != point_id("AAPL-x-item_7-001")


def test_empty_filter_means_no_filter():
    assert SearchFilter().to_qdrant() is None


def test_filter_maps_each_field_to_match_any():
    flt = SearchFilter(tickers=("AAPL", "MSFT"), fiscal_years=(2025,)).to_qdrant()

    assert flt is not None
    assert flt.must == [
        models.FieldCondition(key="ticker", match=models.MatchAny(any=["AAPL", "MSFT"])),
        models.FieldCondition(key="fiscal_year", match=models.MatchAny(any=[2025])),
    ]


def test_payload_has_everything_needed_for_citations_and_filters():
    payload = chunk_payload(make_chunk("NVDA", "Revenue was $130,497 million."))

    for key in ("chunk_id", "text", "ticker", "fiscal_year", "fiscal_period", "period_label",
                "section_key", "section_title", "source_url", "accession"):  # fmt: skip
        assert key in payload
    assert payload["period_label"] == "FY2025"


def _rows(*ids):
    return [(cid, 1.0, {"chunk_id": cid}) for cid in ids]


def test_rrf_rewards_agreement_between_retrievers():
    from filingsqa.index.qdrant_store import reciprocal_rank_fusion

    hits = reciprocal_rank_fusion([_rows("a", "b", "c"), _rows("c", "d", "a")], limit=4)

    assert [h.chunk_id for h in hits][:2] == ["a", "c"]  # both appear in both lists
    assert hits[0].score == 1 / 61 + 1 / 63


def test_rrf_ties_are_broken_deterministically():
    """Regression (BUG-5): equal fused scores used to come back in a different order per call."""
    from filingsqa.index.qdrant_store import reciprocal_rank_fusion

    # "x" and "y" are each rank 1 in one list only: identical fused score
    first = reciprocal_rank_fusion([_rows("x", "p"), _rows("y", "q")], limit=4)
    second = reciprocal_rank_fusion([_rows("y", "q"), _rows("x", "p")], limit=4)

    assert [h.chunk_id for h in first] == [h.chunk_id for h in second] == ["x", "y", "p", "q"]


def test_merged_filter_keeps_own_values_and_fills_gaps():
    own = SearchFilter(tickers=("AAPL",), forms=("10-Q",))

    merged = own.merged(SearchFilter(fiscal_years=(2026,), forms=("10-K",)))

    assert merged == SearchFilter(tickers=("AAPL",), fiscal_years=(2026,), forms=("10-Q",))
