import math

from app.retrieval.bm25 import tokenize


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float | None:
    if not relevant_ids:
        return None
    found = set(retrieved_ids[:k]) & set(relevant_ids)
    return len(found) / len(set(relevant_ids))


def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float | None:
    if not relevant_ids:
        return None
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    relevant = set(relevant_ids)
    return sum(item in relevant for item in top) / k


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: list[str]) -> float | None:
    if not relevant_ids:
        return None
    relevant = set(relevant_ids)
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float | None:
    if not relevant_ids:
        return None
    relevant = set(relevant_ids)
    dcg = sum(
        (1.0 / math.log2(rank + 1))
        for rank, item in enumerate(retrieved_ids[:k], start=1)
        if item in relevant
    )
    ideal_count = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / idcg if idcg else 0.0


def context_coverage(retrieved_texts: list[str], reference_context: str | None) -> float | None:
    if not reference_context:
        return None
    reference_terms = set(tokenize(reference_context))
    if not reference_terms:
        return None
    retrieved_terms = set(tokenize(" ".join(retrieved_texts)))
    return len(reference_terms & retrieved_terms) / len(reference_terms)
