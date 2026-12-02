# EvalForge — Benchmark v1.1.0 Validation & Execution Report (Milestone 2.2)

**Execution Date**: `2026-11-03T21:20:11.589791+00:00`  
**Dataset**: `evalforge-rag-retrieval-benchmark` (`v1.1.0`)  
**Corpus Scope**: 5 Documents | 20 Chunks (700 char window, 100 char overlap)  
**Query Test Suite**: 52 Standardized Queries across 5 Archetypes  
**Retrieval Depth**: Top-K = 3  

---

## 1. Executive Summary

This report presents empirical findings for **Milestone 2.2: Benchmark Validity & Real Model Execution**:
1. **Pretrained Model Execution**: Full execution of native Sentence Transformers (`all-MiniLM-L6-v2`) in a compatible Python 3.11 environment with PyTorch 2.2.2.
2. **Methodological Rigor**: Complete isolation between **Calibration** and **Held-Out Evaluation** partitions using target-grouped stratified splitting to prevent concept leakage.
3. **No-Match Relevance Acceptance**: Evaluates rejection and fallback decisions on held-out out-of-sample data under calibrated thresholds.

---

## 2. Execution Environment & Model Provenance


> [!NOTE]
> **Active Pretrained Model**: `all-MiniLM-L6-v2`
> - **Revision / Commit SHA**: `fa950172e14e3a03c381ab3534a6166f333cdaab`
> - **Dimension**: `384` (Unit $L_2$ Normalized)
> - **PyTorch Version**: `2.2.2`
> - **Sentence Transformers**: `3.3.1`
> - **Dense Encoding Duration**: `1.903s` (Full 20 chunks + 52 queries)


- **Operating System**: `macOS-26.6.2-x86_64-i386-64bit (x86_64)`
- **Python Runtime**: `3.11.15`
- **Corpus & Query Count**: 5 documents, 20 chunks, 52 queries

---

## 3. Aggregate Retrieval Performance (Top-K = 3)

Evaluated on the 44 labelled positive queries:

| Metric | BM25+ (Lexical) | Dense (Semantic) | Hybrid (RRF k=60) | Best Paradigm |
| :--- | :---: | :---: | :---: | :---: |
| **Recall@3** | **0.8068** | **0.9545** | **0.8864** | Dense Semantic |
| **Precision@3** | 0.2879 | 0.3409 | 0.3182 | Dense Semantic |
| **Mean Reciprocal Rank (MRR)** | 0.7576 | 0.8561 | 0.7803 | Dense Semantic |
| **nDCG@3** | 0.7659 | 0.8797 | 0.8075 | Dense Semantic |
| **Context Coverage** | 0.9625 | 1.0000 | 0.9820 | Dense / Hybrid |
| **Execution Duration** | 0.018s | 1.903s | 0.624s | BM25+ (Fastest) |

---

## 4. Query Archetype Breakdown (Recall@3)

| Archetype | Sample Count | BM25+ | Dense | Hybrid (RRF) | Diagnostic Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Exact Keyword** | 12 | 1.0000 | 1.0000 | 1.0000 | Strong lexical match |
| **Paraphrased Semantic** | 12 | 0.5833 | 0.9167 | 0.8333 | Dense resolves vocabulary mismatch |
| **Acronym / Proper Noun** | 10 | 0.8500 | 1.0000 | 0.9000 | High precision across all models |
| **Hard-Negative Distractor** | 10 | 0.8000 | 0.9000 | 0.8000 | Complex numerical and multi-chunk targets |
| **No Relevant Result** | 8 | *N/A* | *N/A* | *N/A* | Evaluated in Section 5 below |

---

## 5. Held-Out No-Match Acceptance & Rejection Validation

Thresholds were calibrated **strictly on the calibration partition** and evaluated on the **held-out evaluation partition**:

| Characteristic / Metric | BM25+ (Lexical) | Dense (Semantic) | Hybrid (RRF) |
| :--- | :---: | :---: | :---: |
| **Frozen Calibrated Threshold (tau)** | `18.2604` | `0.4485` | `0.0328` |
| **In-Sample FAR (Calibration)** | 0.0000 | 0.0000 | 0.2500 |
| **Held-Out FAR (Evaluation)** | **0.0000** | **0.0000** | **0.0000** |
| **Held-Out TRR (Evaluation)** | **1.0000** | **1.0000** | **1.0000** |
| **Held-Out FRR (Evaluation)** | **0.2727** | **0.2273** | **0.3182** |
| **Held-Out TAR (Evaluation)** | **0.7273** | **0.7727** | **0.6818** |
| **Held-Out Confusion Matrix** | TP=16 / FP=0 | TP=17 / FP=0 | TP=15 / FP=0 |
| | TN=4 / FN=6 | TN=4 / FN=5 | TN=4 / FN=7 |

> [!IMPORTANT]
> **Production Reliability Caution**: A low False Acceptance Rate on a 52-query benchmark demonstrates valid statistical separation on this policy corpus, but **does not establish production reliability**. Open-domain user queries contain adversarial inputs, typos, and semantic polysemy that require dynamic confidence calibration and LLM guardrails in production.

---

## 6. Artifact Inventory

- `benchmark/artifacts/results.json`: 156 granular query-retriever records with partition tags.
- `benchmark/artifacts/aggregate_metrics.json`: Machine-readable summary with environment and held-out metrics.
- `benchmark/artifacts/benchmark_report.md`: Publication report.
- `benchmark/artifacts/benchmark_diversity_report.md`: Linguistic, chunk-frequency, and group-split validity audit.
- `benchmark/artifacts/split_config.json`: Deterministic seed and case ID partition mapping.
