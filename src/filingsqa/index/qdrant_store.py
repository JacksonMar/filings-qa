"""Qdrant collection layout, indexing and hybrid search. See ADR-014.

One point per chunk with two named vectors:
- "dense": bge-small embedding of `context + text`, cosine distance;
- "bm25": sparse term vector, IDF applied by Qdrant at query time.
Hybrid search = two prefetch queries (dense, sparse) fused with Reciprocal Rank Fusion inside
Qdrant. Metadata filters (ticker, fiscal year/period, form, section) are payload filters with
payload indexes so they stay fast.
"""

import uuid
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient, models

from filingsqa.index.embeddings import DenseEmbedder, SparseEmbedder
from filingsqa.ingest.models import Chunk

DENSE = "dense"
SPARSE = "bm25"
KEYWORD_INDEXES = ("ticker", "form", "fiscal_period", "section_key", "accession", "chunk_id")
INTEGER_INDEXES = ("fiscal_year",)
_ID_NAMESPACE = uuid.UUID("6f1c3a2e-6d0b-4f43-9a55-5b0f3f2d9a10")


def point_id(chunk_id: str) -> str:
    """Qdrant needs UUID/int IDs; derive a stable UUID from the human-readable chunk ID."""
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


def chunk_payload(chunk: Chunk) -> dict[str, Any]:
    f = chunk.filing
    return {
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "context": chunk.context,
        "content_type": chunk.content_type,
        "section_key": chunk.section_key,
        "section_title": chunk.section_title,
        "chunk_index": chunk.chunk_index,
        "ticker": f.ticker,
        "company": f.company,
        "form": f.form,
        "accession": f.accession,
        "filing_date": f.filing_date.isoformat(),
        "period_end_date": f.period_end_date.isoformat(),
        "fiscal_year": f.fiscal_year,
        "fiscal_period": f.fiscal_period,
        "period_label": f.period_label,
        "source_url": f.source_url,
    }


@dataclass(frozen=True)
class SearchFilter:
    tickers: tuple[str, ...] = ()
    fiscal_years: tuple[int, ...] = ()
    fiscal_periods: tuple[str, ...] = ()
    forms: tuple[str, ...] = ()
    sections: tuple[str, ...] = ()

    def merged(self, other: "SearchFilter") -> "SearchFilter":
        """Field-wise: keep our value, or take the other's where ours is empty."""
        return SearchFilter(
            tickers=self.tickers or other.tickers,
            fiscal_years=self.fiscal_years or other.fiscal_years,
            fiscal_periods=self.fiscal_periods or other.fiscal_periods,
            forms=self.forms or other.forms,
            sections=self.sections or other.sections,
        )

    def to_qdrant(self) -> models.Filter | None:
        conditions: list[models.Condition] = []
        for key, values in (
            ("ticker", self.tickers),
            ("fiscal_year", self.fiscal_years),
            ("fiscal_period", self.fiscal_periods),
            ("form", self.forms),
            ("section_key", self.sections),
        ):
            if values:
                conditions.append(
                    models.FieldCondition(key=key, match=models.MatchAny(any=list(values)))
                )
        return models.Filter(must=conditions) if conditions else None


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    score: float
    payload: dict[str, Any]


def _batches(items: list[Chunk], size: int) -> Iterator[list[Chunk]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


class QdrantStore:
    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
    ) -> None:
        self.client = client
        self.collection = collection
        self.dense = dense
        self.sparse = sparse

    def recreate_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=self.dense.dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for field in KEYWORD_INDEXES:
            self.client.create_payload_index(
                self.collection, field, models.PayloadSchemaType.KEYWORD
            )
        for field in INTEGER_INDEXES:
            self.client.create_payload_index(
                self.collection, field, models.PayloadSchemaType.INTEGER
            )

    def index(self, chunks: Iterable[Chunk], batch_size: int = 64) -> int:
        count = 0
        for batch in _batches(list(chunks), batch_size):
            texts = [c.embedding_text for c in batch]
            dense = self.dense.embed_documents(texts)
            sparse = self.sparse.embed_documents(texts)
            points = [
                models.PointStruct(
                    id=point_id(c.chunk_id),
                    vector={
                        DENSE: d,
                        SPARSE: models.SparseVector(indices=s.indices, values=s.values),
                    },
                    payload=chunk_payload(c),
                )
                for c, d, s in zip(batch, dense, sparse, strict=True)
            ]
            self.client.upsert(self.collection, points=points, wait=True)
            count += len(points)
        return count

    def _ranked(
        self,
        query: list[float] | models.SparseVector,
        using: str,
        flt: models.Filter | None,
        limit: int,
        exact: bool,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        """One retriever's ranked list, ties broken by chunk_id so the order is reproducible."""
        result = self.client.query_points(
            self.collection,
            query=query,
            using=using,
            query_filter=flt,
            limit=limit,
            with_payload=True,
            search_params=models.SearchParams(exact=exact),
        )
        rows = [
            (str(p.payload["chunk_id"]), float(p.score), dict(p.payload))
            for p in result.points
            if p.payload is not None
        ]
        return sorted(rows, key=lambda r: (-r[1], r[0]))

    def hybrid_search(
        self,
        query: str,
        flt: SearchFilter,
        limit: int,
        prefetch_limit: int,
        boost: SearchFilter | None = None,
    ) -> list[SearchHit]:
        """Dense + BM25, fused with Reciprocal Rank Fusion in our code (ADR-028).

        Qdrant's built-in fusion returned many equal scores and broke the ties differently
        from call to call, so identical questions got different contexts (BUG-5). Fusing here
        makes tie-breaking explicit: fused score, then best single rank, then chunk_id.
        """
        qfilter = flt.to_qdrant()
        sparse = self.sparse.embed_query(query)
        dense_vec = self.dense.embed_query(query)
        sparse_vec = models.SparseVector(indices=sparse.indices, values=sparse.values)
        dense_hits = self._ranked(dense_vec, DENSE, qfilter, prefetch_limit, exact=True)
        # sparse search is exact by construction
        sparse_hits = self._ranked(sparse_vec, SPARSE, qfilter, prefetch_limit, exact=False)
        lists = [dense_hits, sparse_hits]
        if boost is not None:
            # Same two searches restricted to the hinted period/form: matching chunks appear in
            # more lists and rise in the fused ranking; nothing else is excluded (ADR-029).
            boosted = flt.merged(boost).to_qdrant()
            lists.append(self._ranked(dense_vec, DENSE, boosted, prefetch_limit, exact=True))
            lists.append(self._ranked(sparse_vec, SPARSE, boosted, prefetch_limit, exact=False))
        return reciprocal_rank_fusion(lists, limit)


RRF_K = 60  # standard constant from Cormack et al. (2009); dampens the weight of top ranks


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float, dict[str, Any]]]], limit: int, k: int = RRF_K
) -> list[SearchHit]:
    """score(d) = sum over lists of 1 / (k + rank_in_list(d)); deterministic ordering."""
    fused: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for ranked in ranked_lists:
        for rank, (chunk_id, _score, payload) in enumerate(ranked, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
            best_rank[chunk_id] = min(best_rank.get(chunk_id, rank), rank)
            payloads[chunk_id] = payload
    order = sorted(fused, key=lambda cid: (-fused[cid], best_rank[cid], cid))
    return [SearchHit(cid, fused[cid], payloads[cid]) for cid in order[:limit]]
