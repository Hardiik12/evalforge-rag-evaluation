from typing import Any

from app.retrieval.base import Retriever


class HybridRetriever:
    """
    Hybrid retriever fusing lexical and dense results via Reciprocal Rank Fusion (RRF).

    Formula (Cormack, Clarke, & Büttcher, SIGIR 2009):
        RRF_score(d) = sum_m ( w_m / (k_rrf + rank_m(d)) )

    Parameters:
      - bm25_retriever: Lexical retriever adhering to Retriever protocol.
      - dense_retriever: Dense retriever adhering to Retriever protocol.
      - rrf_k: Smoothing parameter (standard default: 60) that mitigates the impact of
               outliers ranked near the top of only one list.
      - bm25_weight: Multiplier for BM25 reciprocal ranks (default: 1.0).
                     Values > 1.0 increase importance of exact lexical keyword matches.
      - dense_weight: Multiplier for dense reciprocal ranks (default: 1.0).
                      Values > 1.0 increase importance of semantic paraphrasing.
      - candidate_pool_multiplier: Multiplier on top_k to fetch candidate pool before fusion (default: 3).
    """

    def __init__(
        self,
        bm25_retriever: Retriever,
        dense_retriever: Retriever,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        candidate_pool_multiplier: int = 3,
    ):
        if rrf_k < 1:
            raise ValueError("rrf_k must be an integer >= 1")
        if bm25_weight < 0 or dense_weight < 0:
            raise ValueError("Weights must be non-negative")
        if bm25_weight == 0 and dense_weight == 0:
            raise ValueError("At least one retriever weight must be positive")

        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.candidate_pool_multiplier = candidate_pool_multiplier

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if top_k <= 0 or not query.strip():
            return []

        pool_size = max(top_k * self.candidate_pool_multiplier, 20)

        bm25_results = self.bm25_retriever.search(query, top_k=pool_size)
        dense_results = self.dense_retriever.search(query, top_k=pool_size)

        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, dict[str, Any]] = {}
        fusion_metadata: dict[str, dict[str, Any]] = {}

        # Process BM25 rankings (1-based rank)
        for rank, item in enumerate(bm25_results, start=1):
            cid = item["id"]
            chunk_map[cid] = item
            rrf_contribution = self.bm25_weight / (self.rrf_k + rank)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + rrf_contribution
            fusion_metadata.setdefault(cid, {})["bm25_rank"] = rank
            fusion_metadata[cid]["bm25_score"] = item.get("score")

        # Process Dense rankings (1-based rank)
        for rank, item in enumerate(dense_results, start=1):
            cid = item["id"]
            chunk_map[cid] = item
            rrf_contribution = self.dense_weight / (self.rrf_k + rank)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + rrf_contribution
            fusion_metadata.setdefault(cid, {})["dense_rank"] = rank
            fusion_metadata[cid]["dense_score"] = item.get("score")

        # Deterministic sorting: descending by RRF score, breaking ties ascending by chunk ID
        sorted_items = sorted(rrf_scores.items(), key=lambda x: (-x[1], str(x[0])))

        results = []
        for cid, combined_score in sorted_items[:top_k]:
            item = dict(chunk_map[cid])
            item["score"] = float(combined_score)
            item["fusion_meta"] = fusion_metadata.get(cid, {})
            results.append(item)

        return results
