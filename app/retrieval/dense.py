from typing import Any

from app.retrieval.embeddings import EmbeddingAdapter, cosine_similarity


class DenseEmbeddingRetriever:
    """
    Dense semantic retriever computing cosine similarity over embedding vectors.
    Strictly enforces embedding model compatibility and dimensionality checks.
    """

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        embedding_adapter: EmbeddingAdapter,
    ):
        self.chunks = chunks
        self.adapter = embedding_adapter
        self._vectors: list[list[float]] = []

        if not chunks:
            return

        # Validate or pre-compute embeddings
        texts_to_embed: list[str] = []
        indices_to_embed: list[int] = []

        self._vectors = [[] for _ in chunks]

        for idx, chunk in enumerate(chunks):
            existing_vec = chunk.get("embedding")
            existing_model = chunk.get("embedding_model")

            if existing_vec is not None:
                # Prevent mixing vectors from incompatible models
                if existing_model and existing_model != self.adapter.model_name:
                    raise ValueError(
                        f"Incompatible embedding model on chunk {chunk.get('id')}: "
                        f"chunk was embedded with '{existing_model}', but retriever is using '{self.adapter.model_name}'"
                    )
                if len(existing_vec) != self.adapter.dimension:
                    raise ValueError(
                        f"Incompatible embedding dimension on chunk {chunk.get('id')}: "
                        f"expected {self.adapter.dimension}, found {len(existing_vec)}"
                    )
                self._vectors[idx] = existing_vec
            else:
                texts_to_embed.append(chunk.get("text", ""))
                indices_to_embed.append(idx)

        # Batch compute missing embeddings
        if texts_to_embed:
            computed_vectors = self.adapter.embed_documents(texts_to_embed)
            for idx, vec in zip(indices_to_embed, computed_vectors):
                self._vectors[idx] = vec

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.chunks or top_k <= 0 or not query.strip():
            return []

        query_vec = self.adapter.embed_query(query)
        scored: list[tuple[int, float]] = []

        for idx, chunk_vec in enumerate(self._vectors):
            sim = cosine_similarity(query_vec, chunk_vec)
            if sim > 0.0:
                scored.append((idx, sim))

        # Deterministic sorting: descending by similarity score, breaking ties ascending by chunk index
        scored.sort(key=lambda item: (-item[1], item[0]))

        results = []
        for idx, score in scored[:top_k]:
            item = dict(self.chunks[idx])
            item["score"] = float(score)
            results.append(item)
        return results
