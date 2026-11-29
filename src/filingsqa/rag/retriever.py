"""Retrieval: hybrid search with metadata filters, balanced across companies."""

import math
from typing import Literal, Protocol

from filingsqa.index.qdrant_store import SearchFilter, SearchHit
from filingsqa.index.rerank import Reranker


class SearchBackend(Protocol):
    def hybrid_search(
        self,
        query: str,
        flt: SearchFilter,
        limit: int,
        prefetch_limit: int,
        boost: SearchFilter | None = None,
    ) -> list[SearchHit]: ...


class Retriever:
    def __init__(
        self,
        backend: SearchBackend,
        top_k: int = 16,
        prefetch_k: int = 40,
        multi_ticker: Literal["split", "each"] = "split",
        reranker: Reranker | None = None,
        rerank_candidates: int = 50,
    ) -> None:
        self.backend = backend
        self.top_k = top_k
        self.prefetch_k = prefetch_k
        self.multi_ticker = multi_ticker
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates

    def _search(
        self, query: str, flt: SearchFilter, limit: int, boost: SearchFilter | None
    ) -> list[SearchHit]:
        """Hybrid search; with a reranker, over-fetch candidates and let it pick `limit`."""
        if self.reranker is None:
            return self.backend.hybrid_search(query, flt, limit, self.prefetch_k, boost)
        candidates = self.backend.hybrid_search(
            query, flt, max(limit, self.rerank_candidates), self.prefetch_k, boost
        )
        return self.reranker.rerank(query, candidates, limit)

    def retrieve(
        self,
        query: str,
        flt: SearchFilter,
        top_k: int | None = None,
        boost: SearchFilter | None = None,
    ) -> list[SearchHit]:
        """With several tickers, search each one separately and interleave the results.

        A single search over two companies can return only one company's chunks (e.g. the one
        whose filing uses the query's wording), which silently breaks comparison questions.
        """
        k = top_k or self.top_k
        if len(flt.tickers) <= 1:
            return self._search(query, flt, k, boost)

        # "split": the context stays k chunks; "each": every company gets k (context n*k).
        per_ticker = k if self.multi_ticker == "each" else math.ceil(k / len(flt.tickers))
        results = [
            self._search(
                query,
                SearchFilter(
                    tickers=(ticker,),
                    fiscal_years=flt.fiscal_years,
                    fiscal_periods=flt.fiscal_periods,
                    forms=flt.forms,
                    sections=flt.sections,
                ),
                per_ticker,
                boost,
            )
            for ticker in flt.tickers
        ]
        merged: list[SearchHit] = []
        for rank in range(per_ticker):
            merged.extend(hits[rank] for hits in results if rank < len(hits))
        return merged if self.multi_ticker == "each" else merged[:k]
