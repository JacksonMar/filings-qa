"""Optional re-ranking stage: a cross-encoder reads (question, chunk) pairs (ADR-033).

Hybrid search is good at recall but ranks long numeric tables poorly (ADR-032). A cross-encoder
scores each candidate jointly with the question, which is slower but more precise, so it is
applied only to the top candidates of the hybrid search.
"""

from typing import Protocol

from filingsqa.index.qdrant_store import SearchHit


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[SearchHit], limit: int) -> list[SearchHit]: ...


def rerank_text(hit: SearchHit) -> str:
    """What the cross-encoder reads: the chunk's context header and its text."""
    return f"{hit.payload.get('context', '')}\n{hit.payload.get('text', '')}"


class FastEmbedReranker:
    def __init__(self, model_name: str) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # heavy, load on demand

        self.model_name = model_name
        self._model = TextCrossEncoder(model_name)

    def rerank(self, query: str, hits: list[SearchHit], limit: int) -> list[SearchHit]:
        if not hits:
            return []
        scores = list(self._model.rerank(query, [rerank_text(h) for h in hits]))
        # Ties broken by the original hybrid rank (stable sort), so the order is reproducible.
        order = sorted(range(len(hits)), key=lambda i: -scores[i])
        return [
            SearchHit(hits[i].chunk_id, float(scores[i]), hits[i].payload) for i in order[:limit]
        ]
