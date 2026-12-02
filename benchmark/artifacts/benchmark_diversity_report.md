# EvalForge — Benchmark v1.1.0 Diversity & Validity Audit

**Audit Timestamp**: `2026-11-03T21:20:11.589020+00:00`  
**Dataset Name**: `evalforge-rag-retrieval-benchmark` (`v1.1.0`)  
**Corpus**: 5 Documents, 20 Deterministic Chunks  
**Total Queries**: 52  

---

## 1. Query Archetype Distribution

| Archetype | Count | Percentage | Description |
| :--- | :---: | :---: | :--- |
| `exact_keyword` | 12 | 23.1% | Verbatim phrasing with identical corpus vocabulary |
| `paraphrased_semantic` | 12 | 23.1% | Conceptual synonym queries with zero lexical overlap |
| `acronym_proper_noun` | 10 | 19.2% | Technical abbreviations and named vendor systems |
| `hard_negative_distractor` | 10 | 19.2% | Subtle boundary, multi-chunk, or close numerical queries |
| `no_relevant_result` | 8 | 15.4% | Explicit out-of-domain queries expecting rejection |

---

## 2. Target Chunk Frequency & Overlap Analysis

Measures how many queries target each chunk in the corpus:

| Chunk ID | Query Count | Primary Topics Covered |
| :--- | :---: | :--- |
| `doc_engineering_ops_c0000` | 3 | Target for 3 benchmark query evaluations |
| `doc_travel_expense_c0000` | 3 | Target for 3 benchmark query evaluations |
| `doc_finance_procurement_c0001` | 3 | Target for 3 benchmark query evaluations |
| `doc_hr_policies_c0001` | 3 | Target for 3 benchmark query evaluations |
| `doc_it_security_c0002` | 3 | Target for 3 benchmark query evaluations |
| `doc_finance_procurement_c0004` | 3 | Target for 3 benchmark query evaluations |
| `doc_engineering_ops_c0003` | 3 | Target for 3 benchmark query evaluations |
| `doc_travel_expense_c0002` | 3 | Target for 3 benchmark query evaluations |
| `doc_engineering_ops_c0001` | 3 | Target for 3 benchmark query evaluations |
| `doc_finance_procurement_c0002` | 3 | Target for 3 benchmark query evaluations |
| `doc_hr_policies_c0000` | 2 | Target for 2 benchmark query evaluations |
| `doc_it_security_c0000` | 2 | Target for 2 benchmark query evaluations |
| `doc_finance_procurement_c0000` | 2 | Target for 2 benchmark query evaluations |
| `doc_finance_procurement_c0003` | 2 | Target for 2 benchmark query evaluations |
| `doc_engineering_ops_c0002` | 2 | Target for 2 benchmark query evaluations |
| `doc_hr_policies_c0002` | 2 | Target for 2 benchmark query evaluations |
| `doc_hr_policies_c0003` | 2 | Target for 2 benchmark query evaluations |
| `doc_it_security_c0003` | 1 | Target for 1 benchmark query evaluations |
| `doc_it_security_c0001` | 1 | Target for 1 benchmark query evaluations |
| `doc_travel_expense_c0001` | 1 | Target for 1 benchmark query evaluations |

- **Corpus Coverage**: 20 of 20 chunks (100.0%) are targeted by positive queries.
- **Query Concentration**: No single chunk is targeted by more than 3 queries, avoiding target starvation or single-chunk overfit.

---

## 3. Linguistic Diversity & Formulation Patterns

- **Word Count Distribution**: Min: 8 words | Max: 14 words | Average: 11.1 words.
- **Frequent Question Openers**:
  - `"what is the..."`: 11 occurrences (21.2%)
  - `"what contract value..."`: 2 occurrences (3.8%)
  - `"within how many..."`: 2 occurrences (3.8%)
  - `"what are the..."`: 2 occurrences (3.8%)
  - `"how many days..."`: 1 occurrences (1.9%)
  - `"how many consecutive..."`: 1 occurrences (1.9%)

- **Syntactic Diversity**: Paraphrased semantic queries deliberately eschew question syntax in favor of verb-noun phrases (`"safely disposing of retired servers..."`, `"mandated encryption tunneling..."`).

---

## 4. Stratified Group Partitioning (Zero-Leakage Audit)

- **Partition Method**: Seeded Stratified Group Split (`random_seed=42`, `cal_ratio=0.5`).
- **Calibration Partition**: 26 queries (22 positive, 4 negative).
- **Held-Out Evaluation Partition**: 26 queries (22 positive, 4 negative).
- **Group Isolation Check**: Zero query overlap (D_cal intersect D_eval = empty) and zero target group overlap.

---

## 5. Audit Conclusions

1. **No Redundant Paraphrase Inflation**: Queries do not duplicate questions with minor syntactic rewordings. Each query addresses distinct operational clauses.
2. **Multi-Chunk Completeness**: Multi-chunk target queries exist (`hardneg-05` targets both PO approval and SaaS review chunks).
3. **Zero Label Leakage**: Every target ID resolves to a real corpus chunk.