# Retrieval Pipeline

## Ingestion & Chunking Workflow

1. **Upload & Streaming (`app/api/v1/routes/documents.py`):** Accepts `.txt`, `.md`, and `.pdf` (`SUPPORTED_SUFFIXES`), enforces `MAX_UPLOAD_MB`, computes SHA-256 `content_hash` for deduplication, and sanitizes filenames via `Path(filename).name`.
2. **Text Extraction (`app/ingestion/extract.py`):** Reads UTF-8 text for `.txt`/`.md` and extracts page text via `pypdf.PdfReader` for `.pdf`.
3. **Chunking (`app/ingestion/chunking.py`):** Splits text into overlapping character windows (`chunk_size=800`, `chunk_overlap=120` by default) and persists deterministic chunk IDs `{document_id}_c{index:04d}`.

## Retrieval Engines

```mermaid
flowchart LR
    Query["Query String"] --> BM25["BM25PlusRetriever (k1=1.5, b=0.75, delta=1.0)"]
    Query --> Dense["DenseEmbeddingRetriever (Cosine Similarity)"]
    BM25 -->|"Ranked Hits"| Hybrid["HybridRetriever (RRF k=60)"]
    Dense -->|"Ranked Hits"| Hybrid
    Hybrid --> TopK["Top-K Retrieved Chunks"]
```

### 1. BM25+ Lexical Retrieval (`app/retrieval/bm25.py`)
- Lowercase alphanumeric tokenization (`re.findall(r"[a-z0-9]+", text.lower())`).
- Implements BM25+ (Lv & Zhai, 2011) with strictly non-negative IDF $\ln((N + 1) / n(q))$ and lower-bounded TF normalization ($+\delta$).
- Deterministic tie-breaking by ascending chunk index.

### 2. Dense Semantic Retrieval (`app/retrieval/dense.py`, `app/retrieval/embeddings.py`)
- Computes cosine similarity between unit-normalized query and chunk vectors.
- Enforces `embedding_model` and `dimension` compatibility checks on pre-computed chunk embeddings.
- **Adapters:**
  - `SentenceTransformersEmbeddingAdapter`: Lazy-loads `sentence-transformers` (default `all-MiniLM-L6-v2`, 384-dim).
  - `DeterministicEmbeddingAdapter`: 384-dim feature-hashing adapter for deterministic offline unit tests (synthetic, not semantic).
  - `ControlledSemanticEmbeddingAdapter`: 64-dim orthogonal topic-basis adapter for controlled offline benchmarking (`controlled-semantic-benchmark-v1.1`).

### 3. Hybrid Reciprocal Rank Fusion (`app/retrieval/hybrid.py`)
- Combines BM25+ and Dense rankings using RRF (Cormack et al., 2009):
  $$\text{RRF}(d) = \frac{w_{\text{bm25}}}{k_{\text{rrf}} + \text{rank}_{\text{bm25}}(d)} + \frac{w_{\text{dense}}}{k_{\text{rrf}} + \text{rank}_{\text{dense}}(d)}$$
- Default parameters: `rrf_k=60`, `bm25_weight=1.0`, `dense_weight=1.0`, `candidate_pool_multiplier=3`.
