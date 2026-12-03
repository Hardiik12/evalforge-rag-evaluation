# Evaluation & Metrics

## Retrieval Metrics (`app/evaluation/metrics.py`)

For each labelled evaluation case with retrieved chunk IDs $R = [r_1, \dots, r_m]$ and ground-truth relevant IDs $G$:

1. **Recall@K:**
   $$\text{Recall}@K = \frac{| \text{set}(R[:K]) \cap \text{set}(G) |}{|\text{set}(G)|}$$
2. **Precision@K:**
   $$\text{Precision}@K = \frac{\sum_{r \in R[:K]} \mathbf{1}[r \in \text{set}(G)]}{K}$$
   *(Returns `0.0` if `R[:K]` is empty or `K = 0`.)*
3. **Reciprocal Rank (MRR when averaged):**
   $$\text{RR} = \frac{1}{\text{rank}_1} \text{ for first } r \in R \text{ with } r \in \text{set}(G) \text{ (else } 0.0\text{)}$$
4. **nDCG@K (Binary Relevance):**
   $$\text{DCG}@K = \sum_{i=1}^{\min(K, |R|)} \frac{\mathbf{1}[R_i \in \text{set}(G)]}{\log_2(i + 1)}, \quad \text{nDCG}@K = \frac{\text{DCG}@K}{\text{IDCG}@K}$$
5. **Context Coverage:** Token-level overlap ratio $|\text{tokens}(R_{\text{text}}) \cap \text{tokens}(C_{\text{ref}})| / |\text{tokens}(C_{\text{ref}})|$.

## Explicit Boundary Semantics

- **Undefined (`None`):** When `relevant_ids` is empty (`[]`), `recall_at_k`, `precision_at_k`, `reciprocal_rank`, and `ndcg_at_k` all return `None` so unlabelled cases do not distort mean aggregates. `context_coverage` returns `None` when `reference_context` is `None`, whitespace, or has zero alphanumeric tokens.
- **Duplicate Retrieved Chunk IDs:** `recall_at_k` deduplicates via set intersection; `precision_at_k` and `ndcg_at_k` evaluate **positionally** across `retrieved_ids[:k]`.
- **Precision@K Denominator (`K > len(retrieved)`):** Always uses `k` when `retrieved_ids[:k]` is non-empty (e.g., 1 relevant hit with `K=10` yields `0.1`).
- **K = 0:** `recall_at_k`, `precision_at_k`, and `ndcg_at_k` return `0.0`.

## No-Match Calibration (`app/evaluation/no_match.py`)

Supports `youden_j`, `cost_sensitive`, and `target_frr` score-threshold calibration over stratified group splits (`create_stratified_group_split`) to separate calibration from held-out evaluation.
