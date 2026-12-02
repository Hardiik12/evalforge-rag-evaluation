"""
EvalForge — No-Match and Relevance Acceptance Evaluation Module (Milestone 2.2).

Provides decoupled, mathematically rigorous evaluation of rejection and acceptance
behavior for queries with explicitly zero relevant corpus items versus missing labels.

Capabilities:
  1. Stratified Group Partitioning: Decouples threshold calibration from held-out evaluation
     while grouping related queries by source target chunks to prevent concept leakage.
  2. Cost-Sensitive Threshold Selection: Optimizes threshold under asymmetric penalties for
     false acceptance (hallucination risk) versus false rejection (abstention friction).
  3. Youden's J & Constrained Target-FRR Calibration: Standard statistical baselines.
  4. Separate In-Sample vs Held-Out Reporting: Evaluates generalization without data snooping.
"""

import random
from enum import Enum
from typing import Any


class LabelStatus(str, Enum):
    """Relevance label status for an evaluation case."""

    POSITIVE_MATCH = "positive_match"  # One or more verified relevant chunk IDs
    EXPLICIT_NO_MATCH = "explicit_no_match"  # Explicitly labelled as having no relevant chunks ([])
    MISSING_LABEL = "missing_label"  # Unlabelled case (None or missing field)


def classify_case_label_status(case: dict[str, Any]) -> LabelStatus:
    """
    Distinguish between missing relevance labels and explicitly labelled
    queries with no relevant results.
    """
    if "relevant_chunk_ids" not in case or case["relevant_chunk_ids"] is None:
        return LabelStatus.MISSING_LABEL

    relevant = case["relevant_chunk_ids"]
    if not isinstance(relevant, list):
        return LabelStatus.MISSING_LABEL

    if len(relevant) == 0:
        return LabelStatus.EXPLICIT_NO_MATCH

    return LabelStatus.POSITIVE_MATCH


def assign_query_group(case: dict[str, Any]) -> str:
    """
    Assign a semantic group identifier to prevent query leakage across partitions.
    Queries targeting the same corpus chunks are assigned to the same group.
    Explicit no-match queries are assigned to their distinct topic group.
    """
    status = classify_case_label_status(case)
    if status == LabelStatus.POSITIVE_MATCH:
        targets = sorted(case.get("relevant_chunk_ids") or case.get("relevant_document_ids") or [])
        return f"target_group_{'__'.join(targets)}"
    elif status == LabelStatus.EXPLICIT_NO_MATCH:
        return f"nomatch_group_{case.get('case_id', 'unknown')}"
    else:
        return f"missing_group_{case.get('case_id', 'unknown')}"


def create_stratified_group_split(
    cases: list[dict[str, Any]],
    cal_ratio: float = 0.50,
    random_seed: int = 42,
) -> dict[str, Any]:
    """
    Partition cases into separate calibration and held-out evaluation sets.

    Guarantees:
      - No group overlap: All queries targeting the same underlying chunk/concept reside
        strictly within either calibration or evaluation (zero leakage).
      - Stratification: Both calibration and held-out partitions contain both positive
        and explicit no-match queries.
      - Missing labels exclusion: Unlabelled cases are segregated and excluded from rate calculations.
      - Reproducibility: Seeded deterministic split.
    """
    pos_cases: list[dict[str, Any]] = []
    neg_cases: list[dict[str, Any]] = []
    unlabelled_ids: list[str] = []

    for c in cases:
        st = classify_case_label_status(c)
        if st == LabelStatus.POSITIVE_MATCH:
            pos_cases.append(c)
        elif st == LabelStatus.EXPLICIT_NO_MATCH:
            neg_cases.append(c)
        else:
            unlabelled_ids.append(c.get("case_id", "unknown"))

    # Group positive queries by target chunks
    pos_groups: dict[str, list[str]] = {}
    for c in pos_cases:
        gid = assign_query_group(c)
        pos_groups.setdefault(gid, []).append(c["case_id"])

    # Group negative queries
    neg_groups: dict[str, list[str]] = {}
    for c in neg_cases:
        gid = assign_query_group(c)
        neg_groups.setdefault(gid, []).append(c["case_id"])

    rng = random.Random(random_seed)

    # Split positive groups
    sorted_pos_group_keys = sorted(pos_groups.keys())
    rng.shuffle(sorted_pos_group_keys)

    target_pos_cal = max(1, round(len(pos_cases) * cal_ratio))
    cal_pos_ids: list[str] = []
    eval_pos_ids: list[str] = []
    cal_pos_groups: list[str] = []
    eval_pos_groups: list[str] = []

    for gk in sorted_pos_group_keys:
        group_members = pos_groups[gk]
        if len(cal_pos_ids) < target_pos_cal:
            cal_pos_ids.extend(group_members)
            cal_pos_groups.append(gk)
        else:
            eval_pos_ids.extend(group_members)
            eval_pos_groups.append(gk)

    # Ensure neither partition is empty
    if not eval_pos_ids and len(cal_pos_groups) > 1:
        moved_group = cal_pos_groups.pop()
        moved_members = pos_groups[moved_group]
        eval_pos_groups.append(moved_group)
        for m in moved_members:
            cal_pos_ids.remove(m)
            eval_pos_ids.append(m)

    # Split negative groups
    sorted_neg_group_keys = sorted(neg_groups.keys())
    rng.shuffle(sorted_neg_group_keys)

    target_neg_cal = max(1, round(len(neg_cases) * cal_ratio))
    cal_neg_ids: list[str] = []
    eval_neg_ids: list[str] = []
    cal_neg_groups: list[str] = []
    eval_neg_groups: list[str] = []

    for gk in sorted_neg_group_keys:
        group_members = neg_groups[gk]
        if len(cal_neg_ids) < target_neg_cal:
            cal_neg_ids.extend(group_members)
            cal_neg_groups.append(gk)
        else:
            eval_neg_ids.extend(group_members)
            eval_neg_groups.append(gk)

    if not eval_neg_ids and len(cal_neg_groups) > 1:
        moved_group = cal_neg_groups.pop()
        moved_members = neg_groups[moved_group]
        eval_neg_groups.append(moved_group)
        for m in moved_members:
            cal_neg_ids.remove(m)
            eval_neg_ids.append(m)

    cal_ids = sorted(cal_pos_ids + cal_neg_ids)
    eval_ids = sorted(eval_pos_ids + eval_neg_ids)
    cal_groups_all = sorted(cal_pos_groups + cal_neg_groups)
    eval_groups_all = sorted(eval_pos_groups + eval_neg_groups)

    # Strict assertion of zero group leakage
    overlap_cases = set(cal_ids) & set(eval_ids)
    overlap_groups = set(cal_groups_all) & set(eval_groups_all)
    if overlap_cases:
        raise ValueError(f"Partition leakage detected in cases: {overlap_cases}")
    if overlap_groups:
        raise ValueError(f"Group leakage detected in groups: {overlap_groups}")

    return {
        "random_seed": random_seed,
        "cal_ratio": cal_ratio,
        "total_cases": len(cases),
        "calibration_case_ids": cal_ids,
        "evaluation_case_ids": eval_ids,
        "unlabelled_case_ids": sorted(unlabelled_ids),
        "calibration_groups": cal_groups_all,
        "evaluation_groups": eval_groups_all,
        "calibration_summary": {
            "total": len(cal_ids),
            "positives": len(cal_pos_ids),
            "negatives": len(cal_neg_ids),
        },
        "evaluation_summary": {
            "total": len(eval_ids),
            "positives": len(eval_pos_ids),
            "negatives": len(eval_neg_ids),
        },
    }


def extract_top_score(case_result: dict[str, Any]) -> float:
    """Extract top-1 retrieval score from a case result structure."""
    retrieved = case_result.get("retrieved", [])
    if not retrieved:
        return 0.0
    first = retrieved[0]
    if isinstance(first, dict):
        return float(first.get("score", 0.0))
    return 0.0


def calculate_relevance_acceptance_metrics(
    predictions: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    """
    Calculate False Acceptance Rate (FAR), True Rejection Rate (TRR),
    False Rejection Rate (FRR), and True Acceptance Rate (TAR) for a given threshold.

    - Predictions list entries must contain:
        'status': LabelStatus (or string value)
        'top_score': float
    - Missing label entries are counted but excluded from rate calculations.
    """
    positives = [p for p in predictions if p["status"] == LabelStatus.POSITIVE_MATCH]
    negatives = [p for p in predictions if p["status"] == LabelStatus.EXPLICIT_NO_MATCH]
    missing = [p for p in predictions if p["status"] == LabelStatus.MISSING_LABEL]

    # Positive query evaluation (target: score >= threshold)
    tp = sum(1 for p in positives if p["top_score"] >= threshold)
    fn = sum(1 for p in positives if p["top_score"] < threshold)

    # Negative query evaluation (target: score < threshold)
    fp = sum(1 for p in negatives if p["top_score"] >= threshold)
    tn = sum(1 for p in negatives if p["top_score"] < threshold)

    total_negatives = len(negatives)
    total_positives = len(positives)

    far = (fp / total_negatives) if total_negatives > 0 else 0.0
    trr = (tn / total_negatives) if total_negatives > 0 else 1.0
    frr = (fn / total_positives) if total_positives > 0 else 0.0
    tar = (tp / total_positives) if total_positives > 0 else 0.0

    return {
        "threshold": float(threshold),
        "total_cases": len(predictions),
        "positive_cases": total_positives,
        "explicit_no_match_cases": total_negatives,
        "missing_label_cases": len(missing),
        "true_positives": tp,
        "false_negatives": fn,
        "true_negatives": tn,
        "false_positives": fp,
        "false_acceptance_rate": round(far, 4),
        "true_rejection_rate": round(trr, 4),
        "false_rejection_rate": round(frr, 4),
        "true_acceptance_rate": round(tar, 4),
        "confusion_matrix": {
            "true_positives": tp,
            "false_negatives": fn,
            "true_negatives": tn,
            "false_positives": fp,
        },
    }


def calibrate_threshold_cost_sensitive(
    positive_scores: list[float],
    negative_scores: list[float],
    cost_false_acceptance: float = 1.0,
    cost_false_rejection: float = 1.0,
) -> tuple[float, float]:
    """
    Calibrate acceptance threshold under asymmetric error costs:
      Loss(tau) = Cost_FA * FAR(tau) + Cost_FR * FRR(tau)

    Trade-off:
      - High Cost_FA (e.g. 3.0 vs 1.0): Penalizes hallucination risk, pushing threshold higher.
      - High Cost_FR (e.g. 1.0 vs 3.0): Penalizes missing relevant context, pushing threshold lower.
      - Equal Cost (1.0 vs 1.0): Minimizes (FAR + FRR), mathematically identical to maximizing Youden's J.

    Returns (optimal_threshold, min_loss).
    """
    if not positive_scores and not negative_scores:
        return 0.0, 0.0

    total_pos = len(positive_scores)
    total_neg = len(negative_scores)

    if total_pos == 0:
        return (max(negative_scores) if negative_scores else 0.0), 0.0
    if total_neg == 0:
        return (min(positive_scores) if positive_scores else 0.0), 0.0

    all_scores = sorted(set(positive_scores + negative_scores + [0.0]))
    best_threshold = all_scores[0]
    best_loss = float("inf")

    for candidate in all_scores:
        fn = sum(1 for s in positive_scores if s < candidate)
        fp = sum(1 for s in negative_scores if s >= candidate)

        frr = fn / total_pos
        far = fp / total_neg

        loss = (cost_false_acceptance * far) + (cost_false_rejection * frr)
        if loss < best_loss:
            best_loss = loss
            best_threshold = candidate

    return float(best_threshold), round(best_loss, 4)


def calibrate_threshold_youden(
    positive_scores: list[float],
    negative_scores: list[float],
) -> tuple[float, float]:
    """
    Calibrate acceptance threshold maximizing Youden's J statistic (TAR - FAR).
    Returns (optimal_threshold, max_youden_j).
    """
    if not positive_scores and not negative_scores:
        return 0.0, 0.0

    all_scores = sorted(set(positive_scores + negative_scores + [0.0]))
    best_threshold = all_scores[0]
    best_j = -1.0

    total_pos = len(positive_scores)
    total_neg = len(negative_scores)

    if total_pos == 0 or total_neg == 0:
        return (positive_scores[0] if positive_scores else 0.0), 0.0

    for candidate in all_scores:
        tp = sum(1 for s in positive_scores if s >= candidate)
        fp = sum(1 for s in negative_scores if s >= candidate)

        tar = tp / total_pos
        far = fp / total_neg
        youden_j = tar - far

        if youden_j > best_j:
            best_j = youden_j
            best_threshold = candidate

    return float(best_threshold), round(best_j, 4)


def calibrate_threshold_target_frr(
    positive_scores: list[float],
    max_frr: float = 0.05,
) -> float:
    """
    Calibrate threshold to keep False Rejection Rate (FRR) <= max_frr.
    Finds the highest threshold such that at least (1 - max_frr) fraction of positives pass.
    """
    if not positive_scores:
        return 0.0
    sorted_pos = sorted(positive_scores)
    cutoff_index = int(len(sorted_pos) * max_frr)
    return float(sorted_pos[cutoff_index])


def calibrate_threshold(
    positive_scores: list[float],
    negative_scores: list[float],
    method: str = "youden_j",
    cost_false_acceptance: float = 1.0,
    cost_false_rejection: float = 1.0,
    max_frr: float = 0.05,
) -> tuple[float, str]:
    """Top-level calibration dispatcher returning (threshold, method_description)."""
    if method == "youden_j":
        tau, best_j = calibrate_threshold_youden(positive_scores, negative_scores)
        desc = f"Youden's J Index Optimization (max J = {best_j})"
    elif method == "cost_sensitive":
        tau, min_loss = calibrate_threshold_cost_sensitive(
            positive_scores,
            negative_scores,
            cost_false_acceptance=cost_false_acceptance,
            cost_false_rejection=cost_false_rejection,
        )
        desc = (
            f"Cost-Sensitive Loss Optimization (C_FA={cost_false_acceptance}, "
            f"C_FR={cost_false_rejection}, min_loss={min_loss})"
        )
    elif method == "target_frr":
        tau = calibrate_threshold_target_frr(positive_scores, max_frr=max_frr)
        desc = f"Constrained Target FRR (max_frr <= {max_frr})"
    else:
        tau = 0.0
        desc = f"Uncalibrated fallback (method={method})"
    return tau, desc


def evaluate_no_match(
    case_results: list[dict[str, Any]],
    threshold: float | None = None,
    calibration_method: str = "youden_j",
    cost_false_acceptance: float = 1.0,
    cost_false_rejection: float = 1.0,
    max_frr: float = 0.05,
) -> dict[str, Any]:
    """
    Evaluate no-match rejection performance for a single set of case results.
    If threshold is None, automatically calibrates using the requested method.
    """
    predictions: list[dict[str, Any]] = []
    positive_scores: list[float] = []
    negative_scores: list[float] = []

    for cr in case_results:
        status = classify_case_label_status(cr)
        score = extract_top_score(cr)
        predictions.append({
            "case_id": cr.get("case_id"),
            "status": status,
            "top_score": score,
        })
        if status == LabelStatus.POSITIVE_MATCH:
            positive_scores.append(score)
        elif status == LabelStatus.EXPLICIT_NO_MATCH:
            negative_scores.append(score)

    if threshold is None:
        used_threshold, method_desc = calibrate_threshold(
            positive_scores,
            negative_scores,
            method=calibration_method,
            cost_false_acceptance=cost_false_acceptance,
            cost_false_rejection=cost_false_rejection,
            max_frr=max_frr,
        )
    else:
        used_threshold = threshold
        method_desc = "Fixed manual threshold"

    metrics = calculate_relevance_acceptance_metrics(predictions, used_threshold)
    metrics["calibration_method"] = method_desc
    metrics["positive_score_summary"] = {
        "min": round(min(positive_scores), 4) if positive_scores else None,
        "max": round(max(positive_scores), 4) if positive_scores else None,
        "mean": round(sum(positive_scores) / len(positive_scores), 4) if positive_scores else None,
    }
    metrics["negative_score_summary"] = {
        "min": round(min(negative_scores), 4) if negative_scores else None,
        "max": round(max(negative_scores), 4) if negative_scores else None,
        "mean": round(sum(negative_scores) / len(negative_scores), 4) if negative_scores else None,
    }
    return metrics


def evaluate_held_out_no_match(
    all_case_results: list[dict[str, Any]],
    split_config: dict[str, Any],
    calibration_method: str = "youden_j",
    cost_false_acceptance: float = 1.0,
    cost_false_rejection: float = 1.0,
    max_frr: float = 0.05,
) -> dict[str, Any]:
    """
    Execute strictly isolated threshold calibration and held-out evaluation:
      1. Calibrates threshold tau STRICTLY on calibration partition case results.
      2. Computes in-sample calibration metrics on calibration partition.
      3. Computes out-of-sample held-out evaluation metrics on evaluation partition
         using the frozen tau.
      4. Measures the empirical generalization gap (delta_far, delta_frr).

    Guarantees zero data snooping: held-out evaluation labels are NEVER touched during calibration.
    """
    cal_ids = set(split_config["calibration_case_ids"])
    eval_ids = set(split_config["evaluation_case_ids"])

    cal_results = [cr for cr in all_case_results if cr.get("case_id") in cal_ids]
    eval_results = [cr for cr in all_case_results if cr.get("case_id") in eval_ids]

    # Extract calibration scores
    cal_pos_scores = [
        extract_top_score(cr)
        for cr in cal_results
        if classify_case_label_status(cr) == LabelStatus.POSITIVE_MATCH
    ]
    cal_neg_scores = [
        extract_top_score(cr)
        for cr in cal_results
        if classify_case_label_status(cr) == LabelStatus.EXPLICIT_NO_MATCH
    ]

    # Fit threshold ONLY on calibration data
    calibrated_tau, method_desc = calibrate_threshold(
        cal_pos_scores,
        cal_neg_scores,
        method=calibration_method,
        cost_false_acceptance=cost_false_acceptance,
        cost_false_rejection=cost_false_rejection,
        max_frr=max_frr,
    )

    # In-sample evaluation
    cal_eval = evaluate_no_match(cal_results, threshold=calibrated_tau)
    cal_eval["calibration_method"] = method_desc

    # Out-of-sample held-out evaluation with frozen threshold
    held_out_eval = evaluate_no_match(eval_results, threshold=calibrated_tau)
    held_out_eval["calibration_method"] = f"Frozen from calibration: {method_desc}"

    # Generalization gap analysis
    gap = {
        "delta_far": round(held_out_eval["false_acceptance_rate"] - cal_eval["false_acceptance_rate"], 4),
        "delta_trr": round(held_out_eval["true_rejection_rate"] - cal_eval["true_rejection_rate"], 4),
        "delta_frr": round(held_out_eval["false_rejection_rate"] - cal_eval["false_rejection_rate"], 4),
        "delta_tar": round(held_out_eval["true_acceptance_rate"] - cal_eval["true_acceptance_rate"], 4),
    }

    return {
        "calibrated_threshold": calibrated_tau,
        "calibration_method": method_desc,
        "split_config": {
            "random_seed": split_config.get("random_seed"),
            "cal_ratio": split_config.get("cal_ratio"),
            "calibration_cases_count": len(cal_results),
            "evaluation_cases_count": len(eval_results),
        },
        "calibration_partition_metrics": cal_eval,
        "held_out_evaluation_metrics": held_out_eval,
        "generalization_gap": gap,
    }
