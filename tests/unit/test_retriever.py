from filingsqa.index.qdrant_store import SearchFilter
from filingsqa.rag.retriever import Retriever
from tests.fakes import FakeSearchBackend, make_chunk, make_hit


def _backend():
    hits = [make_hit(make_chunk("AAPL", f"apple {i}", index=i)) for i in range(6)]
    hits += [make_hit(make_chunk("MSFT", f"msft {i}", index=i)) for i in range(6)]
    return FakeSearchBackend(hits)


def test_single_ticker_is_one_search_with_filter():
    backend = _backend()

    hits = Retriever(backend, top_k=4).retrieve("q", SearchFilter(tickers=("AAPL",)))

    assert len(backend.calls) == 1
    assert {h.payload["ticker"] for h in hits} == {"AAPL"}
    assert len(hits) == 4


def test_multi_ticker_searches_each_company_and_interleaves():
    backend = _backend()

    hits = Retriever(backend, top_k=4).retrieve("q", SearchFilter(tickers=("MSFT", "AAPL")))

    assert [c[1].tickers for c in backend.calls] == [("MSFT",), ("AAPL",)]
    assert [h.payload["ticker"] for h in hits] == ["MSFT", "AAPL", "MSFT", "AAPL"]


def test_multi_ticker_keeps_other_filters():
    backend = _backend()

    Retriever(backend).retrieve("q", SearchFilter(tickers=("MSFT", "AAPL"), fiscal_years=(2025,)))

    assert all(c[1].fiscal_years == (2025,) for c in backend.calls)


def test_explicit_top_k_overrides_default():
    backend = _backend()

    hits = Retriever(backend, top_k=8).retrieve("q", SearchFilter(), top_k=3)

    assert len(hits) == 3


def test_each_mode_gives_every_company_full_k():
    backend = _backend()

    hits = Retriever(backend, top_k=3, multi_ticker="each").retrieve(
        "q", SearchFilter(tickers=("MSFT", "AAPL"))
    )

    assert [c[2] for c in backend.calls] == [3, 3]
    assert len(hits) == 6


def test_boost_is_passed_to_every_search():
    backend = _backend()
    boost = SearchFilter(fiscal_years=(2025,), forms=("10-K",))

    Retriever(backend, top_k=4).retrieve("q", SearchFilter(tickers=("MSFT", "AAPL")), boost=boost)

    assert backend.boosts == [boost, boost]


class ReverseReranker:
    """Fake cross-encoder: puts the last candidate first, records what it was given."""

    def __init__(self):
        self.calls = []

    def rerank(self, query, hits, limit):
        self.calls.append((query, [h.chunk_id for h in hits], limit))
        return list(reversed(hits))[:limit]


def test_reranker_sees_more_candidates_and_picks_top_k():
    backend, reranker = _backend(), ReverseReranker()

    hits = Retriever(backend, top_k=2, reranker=reranker, rerank_candidates=5).retrieve(
        "q", SearchFilter(tickers=("AAPL",))
    )

    assert backend.calls[0][2] == 5  # over-fetched candidates
    assert len(reranker.calls[0][1]) == 5
    assert [h.chunk_id for h in hits] == reranker.calls[0][1][::-1][:2]


def test_reranker_runs_per_company_in_comparisons():
    backend, reranker = _backend(), ReverseReranker()

    hits = Retriever(
        backend, top_k=2, multi_ticker="each", reranker=reranker, rerank_candidates=4
    ).retrieve("q", SearchFilter(tickers=("MSFT", "AAPL")))

    assert [c[1].tickers for c in backend.calls] == [("MSFT",), ("AAPL",)]
    assert len(reranker.calls) == 2
    assert {h.payload["ticker"] for h in hits} == {"MSFT", "AAPL"}


def test_rerank_text_includes_context_header():
    from filingsqa.index.rerank import rerank_text
    from tests.fakes import make_chunk, make_hit

    hit = make_hit(make_chunk("NVDA", "Total assets | $206,803"))

    assert rerank_text(hit).startswith("NVDA Corp (NVDA)")
    assert rerank_text(hit).endswith("Total assets | $206,803")


def test_fuse_mode_scores_all_candidates_and_keeps_them():
    backend, reranker = _backend(), ReverseReranker()

    hits = Retriever(
        backend, top_k=5, reranker=reranker, rerank_candidates=5, rerank_mode="fuse"
    ).retrieve("q", SearchFilter(tickers=("AAPL",)))

    assert reranker.calls[0][2] == 5  # the reranker orders every candidate, not just top_k
    assert {h.chunk_id for h in hits} == set(reranker.calls[0][1])


class MoveToFront:
    """Fake cross-encoder: moves one candidate to the front, keeps the rest in hybrid order."""

    def __init__(self, index):
        self.index = index

    def rerank(self, query, hits, limit):
        picked = hits[self.index]
        return [picked, *(h for h in hits if h is not picked)][:limit]


def test_fuse_mode_agreement_on_top_wins():
    backend = _backend()

    hits = Retriever(
        backend, top_k=2, reranker=MoveToFront(0), rerank_candidates=5, rerank_mode="fuse"
    ).retrieve("q", SearchFilter(tickers=("AAPL",)))

    hybrid = [
        h.chunk_id for h in backend.hybrid_search("q", SearchFilter(tickers=("AAPL",)), 5, 40)
    ]
    assert [h.chunk_id for h in hits] == hybrid[:2]


def test_fuse_mode_lifts_but_does_not_crown_a_reranker_only_favourite():
    backend = _backend()
    flt = SearchFilter(tickers=("AAPL",))
    hybrid = [h.chunk_id for h in backend.hybrid_search("q", flt, 5, 40)]

    replaced = Retriever(backend, top_k=5, reranker=MoveToFront(4), rerank_candidates=5).retrieve(
        "q", flt
    )
    fused = Retriever(
        backend, top_k=5, reranker=MoveToFront(4), rerank_candidates=5, rerank_mode="fuse"
    ).retrieve("q", flt)

    assert replaced[0].chunk_id == hybrid[4]  # replace: the cross-encoder alone decides
    fused_ids = [h.chunk_id for h in fused]
    assert fused_ids[0] == hybrid[0]  # fuse: hybrid's first stays first
    assert fused_ids.index(hybrid[4]) < 4  # but the reranker's favourite moved up from last
