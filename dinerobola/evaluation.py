import math
import numpy as np


def positions_overlap(row_a, row_b):
    positions_a = {
        str(row_a["main_position"]).strip(),
        str(row_a["secondary_position"]).strip(),
    }
    positions_b = {
        str(row_b["main_position"]).strip(),
        str(row_b["secondary_position"]).strip(),
    }
    return len(positions_a.intersection(positions_b)) > 0


def compute_profile_distance(row_a, row_b, feature_cols):
    diffs = []
    for col in feature_cols:
        diffs.append(abs(float(row_a[col]) - float(row_b[col])))
    return np.mean(diffs) if len(diffs) > 0 else np.nan


def evaluate_replacement_results(target_row, recommendations_df, feature_cols):
    if recommendations_df.empty:
        return {
            "position_compatibility_rate": np.nan,
            "dominant_foot_match_rate": np.nan,
            "avg_age_gap": np.nan,
            "avg_height_gap": np.nan,
            "avg_profile_distance": np.nan,
        }

    position_matches = []
    foot_matches = []
    age_gaps = []
    height_gaps = []
    profile_distances = []

    for _, rec in recommendations_df.iterrows():
        position_matches.append(1 if positions_overlap(target_row, rec) else 0)
        foot_matches.append(1 if str(rec["dominant_foot"]).strip() == str(target_row["dominant_foot"]).strip() else 0)
        age_gaps.append(abs(float(rec["age"]) - float(target_row["age"])))
        height_gaps.append(abs(float(rec["height_cm"]) - float(target_row["height_cm"])))
        profile_distances.append(compute_profile_distance(target_row, rec, feature_cols))

    return {
        "position_compatibility_rate": np.mean(position_matches),
        "dominant_foot_match_rate": np.mean(foot_matches),
        "avg_age_gap": np.mean(age_gaps),
        "avg_height_gap": np.mean(height_gaps),
        "avg_profile_distance": np.nanmean(profile_distances),
    }


def precision_at_k(retrieved_names, relevance_dict, k=5):
    top_k = retrieved_names[:k]
    rel = [1 if relevance_dict.get(name, 0) > 0 else 0 for name in top_k]
    return np.mean(rel) if len(rel) > 0 else 0.0


def hit_rate_at_k(retrieved_names, relevance_dict, k=5):
    top_k = retrieved_names[:k]
    return 1.0 if any(relevance_dict.get(name, 0) > 0 for name in top_k) else 0.0


def reciprocal_rank(retrieved_names, relevance_dict):
    for i, name in enumerate(retrieved_names, start=1):
        if relevance_dict.get(name, 0) > 0:
            return 1.0 / i
    return 0.0


def dcg_at_k(retrieved_names, relevance_dict, k=5):
    dcg = 0.0
    for i, name in enumerate(retrieved_names[:k], start=1):
        rel = relevance_dict.get(name, 0)
        dcg += (2**rel - 1) / math.log2(i + 1)
    return dcg


def ndcg_at_k(retrieved_names, relevance_dict, k=5):
    dcg = dcg_at_k(retrieved_names, relevance_dict, k)
    ideal_rels = sorted(relevance_dict.values(), reverse=True)[:k]
    ideal_dcg = 0.0
    for i, rel in enumerate(ideal_rels, start=1):
        ideal_dcg += (2**rel - 1) / math.log2(i + 1)
    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0