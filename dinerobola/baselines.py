import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_tfidf(data: pd.DataFrame, text_col: str = "scout_report"):
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
    )
    matrix = vectorizer.fit_transform(data[text_col].fillna("").astype(str))
    return vectorizer, matrix


def position_compatible_candidates(data: pd.DataFrame, target_row: pd.Series) -> pd.DataFrame:
    target_positions = {
        str(target_row["main_position"]).strip(),
        str(target_row["secondary_position"]).strip(),
    }

    mask = data.apply(
        lambda row: (
            str(row["main_position"]).strip() in target_positions
            or str(row["secondary_position"]).strip() in target_positions
        ),
        axis=1,
    )
    return data[mask].copy()


def tfidf_recommend_similar(player_name: str, data: pd.DataFrame, tfidf_matrix, top_k: int = 5) -> pd.DataFrame:
    matches = data.index[data["player_name"].str.lower() == player_name.lower()].tolist()
    if not matches:
        raise ValueError(f"Player '{player_name}' not found.")

    idx = matches[0]
    target_row = data.loc[idx]

    candidate_df = position_compatible_candidates(data, target_row)
    candidate_df = candidate_df[candidate_df.index != idx]

    scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix[candidate_df.index])[0]
    candidate_df = candidate_df.copy()
    candidate_df["similarity_score"] = scores
    return candidate_df.sort_values("similarity_score", ascending=False).head(top_k)


def add_weighted_structured_score(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    df["structured_quality_score"] = (
        0.20 * df["potential_rating"] +
        0.15 * df["vision_rating"] +
        0.15 * df["finishing_rating"] +
        0.10 * df["pace_rating"] +
        0.10 * df["physicality_rating"] +
        0.15 * (df["goals_per90"] * 10.0) +
        0.15 * (df["assists_per90"] * 10.0)
    )

    C = df["structured_quality_score"].mean()
    m = df["minutes_played"].quantile(0.60)

    df["weighted_structured_score"] = (
        (df["minutes_played"] / (df["minutes_played"] + m)) * df["structured_quality_score"]
        + (m / (df["minutes_played"] + m)) * C
    )

    return df


def infer_target_positions_from_query(query_text: str) -> list[str]:
    q = query_text.lower()
    positions = []

    if "striker" in q or "forward" in q or "box finisher" in q:
        positions += ["ST"]
    if "winger" in q or "wide" in q:
        positions += ["LW", "RW"]
    if "attacking midfielder" in q or "playmaker" in q:
        positions += ["AM"]
    if "midfielder" in q and "defense" in q:
        positions += ["DM", "CM"]
    elif "midfielder" in q:
        positions += ["CM", "AM", "DM"]
    if "centre-back" in q or "center-back" in q or "defender" in q:
        positions += ["CB"]
    if "full-back" in q or "fullback" in q:
        positions += ["LB", "RB"]

    return list(dict.fromkeys(positions))


def infer_target_foot_from_query(query_text: str) -> str | None:
    q = query_text.lower()
    if "left-footed" in q or "left footed" in q:
        return "Left"
    if "right-footed" in q or "right footed" in q:
        return "Right"
    return None


def weighted_structured_retrieval(query_text: str, data: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    result = add_weighted_structured_score(data)

    target_positions = infer_target_positions_from_query(query_text)
    target_foot = infer_target_foot_from_query(query_text)

    if len(target_positions) > 0:
        pos_mask = result.apply(
            lambda row: (
                str(row["main_position"]).strip() in target_positions
                or str(row["secondary_position"]).strip() in target_positions
            ),
            axis=1,
        )
        result = result[pos_mask].copy()

    if target_foot is not None:
        result = result[result["dominant_foot"].str.lower() == target_foot.lower()].copy()

    return result.sort_values("weighted_structured_score", ascending=False).head(top_k)