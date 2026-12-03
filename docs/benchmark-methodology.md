# Benchmark Methodology & Limitations

## Benchmark Runner (`benchmarks/run_retrieval_benchmark.py`)

Reproducible CLI entry point:
```bash
python benchmarks/run_retrieval_benchmark.py \
  --db-path :memory: \
  --dataset benchmark/benchmark_dataset_v1_1.json \
  --top-k 3 \
  --embedding-type controlled \
  --artifacts-dir /tmp/p01_bench_out
```

## Dataset v1.1 Composition & Provenance

- **Dataset:** `benchmark/benchmark_dataset_v1_1.json` (`version: 1.1.0`, SHA-256: `d6a9cae084da7b765f1c3333ee9e5c593260de6eda0c39e347d6e3023b7ce7ad`).
- **Corpus:** 5 synthetic corporate policy documents in `benchmark/corpus/` chunked into 20 chunks (`chunk_size=700`, `chunk_overlap=100`).
- **Queries:** 52 queries total:
  - 44 positive queries with ground-truth document/chunk targets (`exact_keyword`: 12, `paraphrased_semantic`: 12, `acronym_proper_noun`: 10, `hard_negative_distractor`: 10).
  - 8 explicit no-match queries (`no_relevant_result`).
- **Split Methodology:** Stratified group split (`cal_ratio=0.50`, `random_seed=42`) grouping by target chunk so threshold calibration (`youden_j`) never leaks target groups into the held-out evaluation partition.

## Controlled Benchmark Results (Top-K = 3)

Run with `--embedding-type controlled` (`controlled-semantic-benchmark-v1.1`, 64-dim synthetic offline adapter):

| Retriever | Recall@3 | Precision@3 | MRR | nDCG@3 |
|---|---:|---:|---:|---:|
| BM25+ | 0.8068 | 0.2879 | 0.7576 | 0.7659 |
| Dense (Controlled 64-dim) | 0.9886 | 0.3485 | 0.7841 | 0.8351 |
| Hybrid (RRF $k=60$) | 0.9773 | 0.3485 | 0.7955 | 0.8445 |

## Benchmark v2 Certification Status

`benchmark/v2/benchmark_dataset_v2.json` (SHA-256: `1efac017ad273c873e54b9afdee6e7d83bf61de30bc0b8d3e97b62a143c6706d`) and `benchmark/v2/phase_3_5_certification_manifest.json` record:
- **Certification Status:** `UNCERTIFIED_PENDING_HUMAN_ANNOTATION`
- **Campaign Status:** `BLOCKED_ON_HUMAN_PARTICIPATION`
- **Certified Cases:** `0` | **Pending Cases:** `168` | **Authentic Human Submissions:** `0`

Staged v2 records must **not** be described as human-certified ground truth.

## Limitations & Threats to Validity

1. **Small-Sample Synthetic Corpus:** 5 documents / 52 queries validate pipeline mechanics and rank behavior, not open-domain generalization.
2. **Controlled Offline Adapter:** `controlled-semantic-benchmark-v1.1` (64-dim) uses pre-configured orthogonal topic basis vectors; its metrics must not be cited as general proof of real-world dense/hybrid superiority over BM25+.
