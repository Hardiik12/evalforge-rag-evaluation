"""
EvalForge — Unit and Integration Tests for Milestone 2.1.

Tests:
  - Distinction between missing relevance labels and explicit no-match queries
  - No-match evaluation metrics: FAR, TRR, FRR, TAR
  - Threshold calibration methods (Youden's J, Target FRR)
  - Corpus integrity and stable chunk ID validation for Benchmark v1.1.0
  - Schema and completeness of generated artifacts (results.json, aggregate_metrics.json, benchmark_report.md)
  - Real pretrained embedding failure diagnostics and non-substitution adherence
"""

import json
from pathlib import Path

import pytest

from app.evaluation.no_match import (
    LabelStatus,
    assign_query_group,
    calculate_relevance_acceptance_metrics,
    calibrate_threshold_cost_sensitive,
    calibrate_threshold_target_frr,
    calibrate_threshold_youden,
    classify_case_label_status,
    create_stratified_group_split,
    evaluate_held_out_no_match,
    evaluate_no_match,
)
from app.ingestion.chunking import chunk_text
from benchmarks.run_retrieval_benchmark import (
    attempt_real_pretrained_experiment,
)


def test_classify_case_label_status():
    """Verify distinct identification of positive, explicit no-match, and missing label queries."""
    # Positive match
    assert (
        classify_case_label_status({"relevant_chunk_ids": ["doc_hr_c0001"]})
        == LabelStatus.POSITIVE_MATCH
    )
    assert (
        classify_case_label_status({"relevant_chunk_ids": ["c1", "c2"]})
        == LabelStatus.POSITIVE_MATCH
    )

    # Explicit no-match (ground truth: zero relevant chunks)
    assert classify_case_label_status({"relevant_chunk_ids": []}) == LabelStatus.EXPLICIT_NO_MATCH

    # Missing label / unlabelled
    assert classify_case_label_status({"relevant_chunk_ids": None}) == LabelStatus.MISSING_LABEL
    assert classify_case_label_status({}) == LabelStatus.MISSING_LABEL
    assert (
        classify_case_label_status({"relevant_chunk_ids": "not_a_list"})
        == LabelStatus.MISSING_LABEL
    )


def test_relevance_acceptance_metrics_mathematical_correctness():
    """Verify exact formula behavior for FAR, TRR, FRR, and TAR."""
    predictions = [
        # 4 Positives: target score >= threshold
        {"status": LabelStatus.POSITIVE_MATCH, "top_score": 0.9},
        {"status": LabelStatus.POSITIVE_MATCH, "top_score": 0.8},
        {"status": LabelStatus.POSITIVE_MATCH, "top_score": 0.7},
        {"status": LabelStatus.POSITIVE_MATCH, "top_score": 0.3},  # False Rejection at tau=0.5
        # 4 Negatives: target score < threshold
        {"status": LabelStatus.EXPLICIT_NO_MATCH, "top_score": 0.1},
        {"status": LabelStatus.EXPLICIT_NO_MATCH, "top_score": 0.2},
        {"status": LabelStatus.EXPLICIT_NO_MATCH, "top_score": 0.4},
        {"status": LabelStatus.EXPLICIT_NO_MATCH, "top_score": 0.6},  # False Acceptance at tau=0.5
        # 2 Missing labels (must be excluded from rate computations)
        {"status": LabelStatus.MISSING_LABEL, "top_score": 0.5},
        {"status": LabelStatus.MISSING_LABEL, "top_score": 0.8},
    ]

    metrics = calculate_relevance_acceptance_metrics(predictions, threshold=0.5)

    assert metrics["total_cases"] == 10
    assert metrics["positive_cases"] == 4
    assert metrics["explicit_no_match_cases"] == 4
    assert metrics["missing_label_cases"] == 2

    # Positives: 3 >= 0.5 (TP), 1 < 0.5 (FN)
    assert metrics["true_positives"] == 3
    assert metrics["false_negatives"] == 1
    # Negatives: 1 >= 0.5 (FP), 3 < 0.5 (TN)
    assert metrics["false_positives"] == 1
    assert metrics["true_negatives"] == 3

    # Rates
    assert metrics["false_acceptance_rate"] == pytest.approx(1 / 4)
    assert metrics["true_rejection_rate"] == pytest.approx(3 / 4)
    assert metrics["false_rejection_rate"] == pytest.approx(1 / 4)
    assert metrics["true_acceptance_rate"] == pytest.approx(3 / 4)

    # TRR = 1 - FAR, TAR = 1 - FRR
    assert metrics["true_rejection_rate"] == pytest.approx(1.0 - metrics["false_acceptance_rate"])
    assert metrics["true_acceptance_rate"] == pytest.approx(1.0 - metrics["false_rejection_rate"])


def test_threshold_calibration_algorithms():
    """Verify Youden's J statistic and Target-FRR threshold optimization."""
    positives = [0.70, 0.75, 0.80, 0.85, 0.90]
    negatives = [0.10, 0.15, 0.20, 0.25, 0.60]

    # Youden's J maximizes (TAR - FAR). At threshold 0.70:
    # TAR = 5/5 = 1.0, FAR = 0/5 = 0.0 -> J = 1.0 (perfect separation)
    opt_thresh, best_j = calibrate_threshold_youden(positives, negatives)
    assert opt_thresh == pytest.approx(0.70)
    assert best_j == pytest.approx(1.0)

    # Target FRR: maximum threshold ensuring FRR <= 0.0
    thresh_zero_frr = calibrate_threshold_target_frr(positives, max_frr=0.0)
    assert thresh_zero_frr == pytest.approx(0.70)


def test_evaluate_no_match_end_to_end():
    """Verify evaluate_no_match integrates case results and produces calibrated outputs."""
    case_results = [
        {
            "case_id": "p1",
            "relevant_chunk_ids": ["c1"],
            "retrieved": [{"chunk_id": "c1", "score": 0.85}],
        },
        {
            "case_id": "p2",
            "relevant_chunk_ids": ["c2"],
            "retrieved": [{"chunk_id": "c2", "score": 0.75}],
        },
        {
            "case_id": "n1",
            "relevant_chunk_ids": [],
            "retrieved": [{"chunk_id": "c3", "score": 0.10}],
        },
        {
            "case_id": "n2",
            "relevant_chunk_ids": [],
            "retrieved": [{"chunk_id": "c4", "score": 0.15}],
        },
        {
            "case_id": "u1",
            "relevant_chunk_ids": None,
            "retrieved": [{"chunk_id": "c1", "score": 0.90}],
        },
    ]

    res = evaluate_no_match(case_results, calibration_method="youden_j")
    assert res["positive_cases"] == 2
    assert res["explicit_no_match_cases"] == 2
    assert res["missing_label_cases"] == 1
    assert res["false_acceptance_rate"] == 0.0
    assert res["true_rejection_rate"] == 1.0
    assert res["false_rejection_rate"] == 0.0
    assert res["true_acceptance_rate"] == 1.0
    assert res["threshold"] == pytest.approx(0.75)


def test_benchmark_dataset_v1_1_specification_integrity():
    """Verify Benchmark v1.1.0 satisfies all required properties and stable IDs."""
    dataset_path = Path("benchmark/benchmark_dataset_v1_1.json")
    assert dataset_path.exists(), "benchmark_dataset_v1_1.json must exist"

    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert raw["version"] == "1.1.0"
    cases = raw["cases"]

    # At least 50 queries
    assert len(cases) >= 50
    assert len(cases) == 52

    # Verify query archetypes
    categories = {c.get("category") for c in cases}
    expected_categories = {
        "exact_keyword",
        "paraphrased_semantic",
        "acronym_proper_noun",
        "hard_negative_distractor",
        "no_relevant_result",
    }
    assert categories == expected_categories

    # Verify counts per archetype
    counts = {cat: sum(1 for c in cases if c.get("category") == cat) for cat in expected_categories}
    assert counts["exact_keyword"] == 12
    assert counts["paraphrased_semantic"] == 12
    assert counts["acronym_proper_noun"] == 10
    assert counts["hard_negative_distractor"] == 10
    assert counts["no_relevant_result"] == 8

    # Explicit no-match cases
    no_match_cases = [c for c in cases if c["category"] == "no_relevant_result"]
    assert len(no_match_cases) == 8
    for c in no_match_cases:
        assert c.get("relevant_chunk_ids") == []

    # Multi-target cases exist
    multi_target = [c for c in cases if len(c.get("relevant_chunk_ids", [])) > 1]
    assert len(multi_target) >= 2


def test_corpus_indexing_and_relevance_label_resolution():
    """Verify all 5 documents in corpus produce valid chunks matching all dataset labels."""
    corpus_dir = Path("benchmark/corpus")
    doc_names = [
        "doc_hr_policies",
        "doc_it_security",
        "doc_engineering_ops",
        "doc_travel_expense",
        "doc_finance_procurement",
    ]

    all_chunk_ids = set()
    for d in doc_names:
        p = corpus_dir / f"{d}.txt"
        assert p.exists(), f"Corpus file {p} must exist"
        text = p.read_text(encoding="utf-8")
        chunks = chunk_text(text, chunk_size=700, overlap=100)
        for idx in range(len(chunks)):
            all_chunk_ids.add(f"{d}_c{idx:04d}")

    # 5 documents produce 20 deterministic chunks
    assert len(all_chunk_ids) == 20

    # Every target chunk ID in benchmark v1.1 must exist in the corpus
    ds = json.loads(Path("benchmark/benchmark_dataset_v1_1.json").read_text(encoding="utf-8"))
    for c in ds["cases"]:
        for target in c.get("relevant_chunk_ids", []):
            assert target in all_chunk_ids, (
                f"Target {target} in case {c['case_id']} not found in corpus!"
            )


def test_real_pretrained_experiment_failure_diagnostics():
    """Verify real Sentence Transformers experiment failure is diagnosed honestly without mock substitution."""
    status = attempt_real_pretrained_experiment("all-MiniLM-L6-v2")
    assert isinstance(status, dict)
    assert status["model_name"] == "all-MiniLM-L6-v2"
    assert status["substitution_performed"] is False
    assert status["normalization"] == "L2 (unit norm = 1.0)"

    # When sentence-transformers cannot be imported in this runtime
    if status["status"] == "FAILED_UNAVAILABLE":
        assert "error_type" in status
        assert "error_message" in status
        assert "platform_diagnostics" in status
        assert "root_cause" in status["platform_diagnostics"]


def test_generated_artifacts_structure():
    """Verify artifacts on disk adhere to required schemas and contain all necessary fields."""
    artifacts_dir = Path("benchmark/artifacts")
    results_path = artifacts_dir / "results.json"
    aggregate_path = artifacts_dir / "aggregate_metrics.json"
    report_path = artifacts_dir / "benchmark_report.md"

    assert results_path.exists(), "results.json artifact must exist"
    assert aggregate_path.exists(), "aggregate_metrics.json artifact must exist"
    assert report_path.exists(), "benchmark_report.md artifact must exist"

    # Validate results.json
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert len(results) == 52 * 3  # 52 cases across 3 retrievers
    first_res = results[0]
    required_res_keys = {
        "query_id",
        "query_text",
        "query_archetype",
        "retriever",
        "model_metadata",
        "benchmark_dataset_version",
        "ground_truth_chunk_ids",
        "ranked_chunk_ids",
        "retrieval_scores",
        "per_query_metrics",
        "acceptance_decision",
    }
    assert required_res_keys.issubset(set(first_res.keys()))

    # Validate aggregate_metrics.json
    agg = json.loads(aggregate_path.read_text(encoding="utf-8"))
    assert "benchmark_metadata" in agg
    assert "corpus_statistics" in agg
    assert "real_pretrained_experiment" in agg
    assert "controlled_retrieval_benchmarks" in agg

    assert agg["corpus_statistics"]["total_documents"] == 5
    assert agg["corpus_statistics"]["total_chunks"] == 20

    benchmarks = agg["controlled_retrieval_benchmarks"]
    for ret in ["bm25", "dense", "hybrid"]:
        assert ret in benchmarks
        assert "summary" in benchmarks[ret]
        assert "archetype_performance" in benchmarks[ret]
        assert "no_match_evaluation" in benchmarks[ret]

    # Validate benchmark_report.md
    report_text = report_path.read_text(encoding="utf-8")
    assert "EvalForge" in report_text
    assert "Executive Summary" in report_text
    assert "Aggregate Retrieval Performance" in report_text
    assert "Query Archetype Breakdown" in report_text
    assert "Held-Out No-Match Acceptance & Rejection Validation" in report_text

    # Validate diversity report and split config
    diversity_path = artifacts_dir / "benchmark_diversity_report.md"
    split_path = artifacts_dir / "split_config.json"
    assert diversity_path.exists(), "benchmark_diversity_report.md must exist"
    assert split_path.exists(), "split_config.json must exist"

    div_text = diversity_path.read_text(encoding="utf-8")
    assert "Archetype Distribution" in div_text
    assert "Target Chunk Frequency" in div_text
    assert "Stratified Group Partitioning" in div_text

    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    assert "random_seed" in split_data
    assert "calibration_case_ids" in split_data
    assert "evaluation_case_ids" in split_data


def test_calibration_evaluation_split_isolation_and_reproducibility():
    """Verify that create_stratified_group_split ensures complete partition isolation and is reproducible."""
    dataset_path = Path("benchmark/benchmark_dataset_v1_1.json")
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = raw["cases"]

    split1 = create_stratified_group_split(cases, cal_ratio=0.5, random_seed=42)
    cal_ids = set(split1["calibration_case_ids"])
    eval_ids = set(split1["evaluation_case_ids"])

    # Disjointness: cal and eval partitions must share zero cases
    assert cal_ids.isdisjoint(eval_ids)
    assert len(cal_ids) + len(eval_ids) == len(cases)
    assert len(cal_ids) == 26
    assert len(eval_ids) == 26

    # Determinism: same seed yields identical partition
    split2 = create_stratified_group_split(cases, cal_ratio=0.5, random_seed=42)
    assert split1["calibration_case_ids"] == split2["calibration_case_ids"]
    assert split1["evaluation_case_ids"] == split2["evaluation_case_ids"]

    # Seed sensitivity: different seed alters partitioning
    split_diff = create_stratified_group_split(cases, cal_ratio=0.5, random_seed=999)
    assert split1["calibration_case_ids"] != split_diff["calibration_case_ids"]


def test_group_leakage_prevention():
    """Verify queries targeting the same underlying chunk/concept reside strictly within one partition."""
    dataset_path = Path("benchmark/benchmark_dataset_v1_1.json")
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = raw["cases"]

    split = create_stratified_group_split(cases, cal_ratio=0.5, random_seed=42)
    cal_ids = set(split["calibration_case_ids"])
    eval_ids = set(split["evaluation_case_ids"])

    cases_by_id = {c["case_id"]: c for c in cases}
    cal_groups = {assign_query_group(cases_by_id[cid]) for cid in cal_ids}
    eval_groups = {assign_query_group(cases_by_id[cid]) for cid in eval_ids}

    # Strict zero group leakage
    assert cal_groups.isdisjoint(eval_groups)


def test_missing_label_exclusion_from_splits_and_metrics():
    """Verify unlabelled/missing cases are segregated and excluded from rate calculations."""
    cases = [
        {"case_id": "p1", "relevant_chunk_ids": ["c1"]},
        {"case_id": "p2", "relevant_chunk_ids": ["c2"]},
        {"case_id": "n1", "relevant_chunk_ids": []},
        {"case_id": "m1", "relevant_chunk_ids": None},
        {"case_id": "m2"},  # Missing field
    ]

    split = create_stratified_group_split(cases, cal_ratio=0.5, random_seed=42)
    assert "m1" in split["unlabelled_case_ids"]
    assert "m2" in split["unlabelled_case_ids"]
    assert "m1" not in split["calibration_case_ids"]
    assert "m1" not in split["evaluation_case_ids"]

    # Metrics calculation must not include missing labels in rates
    predictions = [
        {"status": LabelStatus.POSITIVE_MATCH, "top_score": 0.8},
        {"status": LabelStatus.EXPLICIT_NO_MATCH, "top_score": 0.2},
        {"status": LabelStatus.MISSING_LABEL, "top_score": 0.5},
    ]
    res = calculate_relevance_acceptance_metrics(predictions, threshold=0.6)
    assert res["positive_cases"] == 1
    assert res["explicit_no_match_cases"] == 1
    assert res["missing_label_cases"] == 1
    assert res["false_acceptance_rate"] == 0.0
    assert res["false_rejection_rate"] == 0.0


def test_cost_sensitive_threshold_selection_tradeoffs():
    """Verify cost-sensitive loss shifts threshold according to asymmetric error penalties."""
    positives = [0.4, 0.6, 0.7, 0.8, 0.9]
    negatives = [0.1, 0.3, 0.5, 0.65]

    # Equal costs: mathematically equivalent to maximizing Youden's J
    tau_equal, _loss_equal = calibrate_threshold_cost_sensitive(
        positives, negatives, cost_false_acceptance=1.0, cost_false_rejection=1.0
    )
    tau_youden, _j_val = calibrate_threshold_youden(positives, negatives)
    assert tau_equal == pytest.approx(tau_youden)

    # Heavily penalize false acceptance (Cost_FA = 5.0, Cost_FR = 1.0)
    # Pushes threshold higher to avoid accepting negative items
    tau_high_fa, _ = calibrate_threshold_cost_sensitive(
        positives, negatives, cost_false_acceptance=5.0, cost_false_rejection=1.0
    )
    assert tau_high_fa >= tau_equal

    # Heavily penalize false rejection (Cost_FA = 1.0, Cost_FR = 5.0)
    # Pushes threshold lower to avoid rejecting positive items
    tau_high_fr, _ = calibrate_threshold_cost_sensitive(
        positives, negatives, cost_false_acceptance=1.0, cost_false_rejection=5.0
    )
    assert tau_high_fr <= tau_equal


def test_held_out_metric_computation_and_confusion_matrix():
    """Verify evaluate_held_out_no_match never snoops held-out labels and computes confusion matrix."""
    case_results = [
        # Calibration partition
        {"case_id": "c_pos1", "relevant_chunk_ids": ["chunk_a"], "retrieved": [{"chunk_id": "chunk_a", "score": 0.85}]},
        {"case_id": "c_pos2", "relevant_chunk_ids": ["chunk_b"], "retrieved": [{"chunk_id": "chunk_b", "score": 0.75}]},
        {"case_id": "c_neg1", "relevant_chunk_ids": [], "retrieved": [{"chunk_id": "chunk_c", "score": 0.20}]},
        {"case_id": "c_neg2", "relevant_chunk_ids": [], "retrieved": [{"chunk_id": "chunk_d", "score": 0.30}]},
        # Held-out evaluation partition
        {"case_id": "e_pos1", "relevant_chunk_ids": ["chunk_e"], "retrieved": [{"chunk_id": "chunk_e", "score": 0.80}]},
        {"case_id": "e_pos2", "relevant_chunk_ids": ["chunk_f"], "retrieved": [{"chunk_id": "chunk_f", "score": 0.40}]},
        {"case_id": "e_neg1", "relevant_chunk_ids": [], "retrieved": [{"chunk_id": "chunk_g", "score": 0.25}]},
        {"case_id": "e_neg2", "relevant_chunk_ids": [], "retrieved": [{"chunk_id": "chunk_h", "score": 0.80}]},
    ]
    split_config = {
        "calibration_case_ids": ["c_pos1", "c_pos2", "c_neg1", "c_neg2"],
        "evaluation_case_ids": ["e_pos1", "e_pos2", "e_neg1", "e_neg2"],
    }

    eval_out = evaluate_held_out_no_match(case_results, split_config, calibration_method="youden_j")

    assert eval_out["calibrated_threshold"] == pytest.approx(0.75)

    # In-sample calibration: perfect separation at tau=0.75
    assert eval_out["calibration_partition_metrics"]["false_acceptance_rate"] == 0.0
    assert eval_out["calibration_partition_metrics"]["false_rejection_rate"] == 0.0

    # Held-out evaluation: 1 FP, 1 FN, 1 TP, 1 TN
    ho_metrics = eval_out["held_out_evaluation_metrics"]
    cm = ho_metrics["confusion_matrix"]
    assert cm["true_positives"] == 1
    assert cm["false_negatives"] == 1
    assert cm["true_negatives"] == 1
    assert cm["false_positives"] == 1
    assert ho_metrics["false_acceptance_rate"] == pytest.approx(0.5)
    assert ho_metrics["false_rejection_rate"] == pytest.approx(0.5)

    # Generalization gap
    assert eval_out["generalization_gap"]["delta_far"] == pytest.approx(0.5)
    assert eval_out["generalization_gap"]["delta_frr"] == pytest.approx(0.5)


def test_threshold_persistence_and_reproducible_partitioning():
    """Verify stored split configuration accurately matches benchmark dataset cases."""
    split_path = Path("benchmark/artifacts/split_config.json")
    assert split_path.exists()

    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    assert split_data["total_cases"] == 52
    assert len(split_data["calibration_case_ids"]) == 26
    assert len(split_data["evaluation_case_ids"]) == 26

    # Re-run splitting with persisted seed to verify bit-exact consistency
    dataset_path = Path("benchmark/benchmark_dataset_v1_1.json")
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))["cases"]
    recomputed = create_stratified_group_split(
        cases,
        cal_ratio=split_data["cal_ratio"],
        random_seed=split_data["random_seed"],
    )

    assert recomputed["calibration_case_ids"] == split_data["calibration_case_ids"]
    assert recomputed["evaluation_case_ids"] == split_data["evaluation_case_ids"]
