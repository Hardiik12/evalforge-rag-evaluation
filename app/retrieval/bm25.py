import math
import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Plus:
    """
    BM25+ ranking function (Lv & Zhai, 2011).

    Solves the BM25 deficiency where long documents are over-penalized and avoids
    negative IDF on small corpora or frequent terms by lower-bounding the TF
    normalization with delta and using strictly positive IDF:
        IDF(q) = ln((N + 1) / n(q))
    """

    def __init__(
        self,
        corpus_tokens: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 1.0,
    ):
        self.k1 = k1
        self.b = b
        self.delta = delta
        self.corpus_size = len(corpus_tokens)
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avgdl = sum(self.doc_lens) / self.corpus_size if self.corpus_size > 0 else 0.0
        self.doc_freqs = [Counter(doc) for doc in corpus_tokens]

        # Document frequencies across corpus
        df = Counter()
        for doc in self.doc_freqs:
            for word in doc:
                df[word] += 1

        # Strictly non-negative / positive IDF: ln((N + 1) / n) > 0 for all n <= N
        self.idf = {word: math.log((self.corpus_size + 1.0) / count) for word, count in df.items()}

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.corpus_size
        if self.corpus_size == 0 or self.avgdl == 0:
            return scores

        for q in query_tokens:
            if q not in self.idf:
                continue
            q_idf = self.idf[q]
            for idx, doc_freq in enumerate(self.doc_freqs):
                freq = doc_freq.get(q, 0)
                if freq > 0:
                    doc_len = self.doc_lens[idx]
                    denom = self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl)) + freq
                    tf = ((self.k1 + 1.0) * freq / denom) + self.delta
                    scores[idx] += q_idf * tf
        return scores


class BM25PlusRetriever:
    """Lexical retriever powered by BM25+."""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75, delta: float = 1.0):
        self.chunks = chunks
        self.corpus_tokens = [tokenize(c.get("text", "")) for c in chunks]
        self.index = (
            BM25Plus(self.corpus_tokens, k1=k1, b=b, delta=delta) if self.corpus_tokens else None
        )

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not self.index or top_k <= 0:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)
        # Deterministic sorting: descending by score, breaking ties ascending by original chunk index
        ranked = sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))
        results = []
        for idx, score in ranked[:top_k]:
            if score <= 0.0:
                continue
            item = dict(self.chunks[idx])
            item["score"] = float(score)
            results.append(item)
        return results


# Backward compatibility alias
BM25Retriever = BM25PlusRetriever
