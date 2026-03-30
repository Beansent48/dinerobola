import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from .config import PROFILE_DISTANCE_FEATURES
from .baselines import position_compatible_candidates
from .embeddings import prepare_texts_for_model, encode_texts


def recommend_by_player(player_name: str, data: pd.DataFrame, embeddings, top_k: int = 5) -> pd.DataFrame:
    matches = data.index[data["player_name"].str.lower() == player_name.lower()].tolist()
    if not matches:
        raise ValueError(f"Player '{player_name}' not found.")

    idx = matches[0]
    target_row = data.loc[idx]

    candidate_df = position_compatible_candidates(data, target_row)
    candidate_df = candidate_df[candidate_df.index != idx].copy()

    candidate_embeddings = embeddings[candidate_df.index]
    query_embedding = embeddings[idx]

    scores = cosine_similarity([query_embedding], candidate_embeddings)[0]
    candidate_df["similarity_score"] = scores
    return candidate_df.sort_values("similarity_score", ascending=False).head(top_k)


def retrieve_by_query(query_text: str, data: pd.DataFrame, embeddings, model, model_key: str, top_k: int = 5) -> pd.DataFrame:
    query_prepared = prepare_texts_for_model(model_key, [query_text], mode="query")
    query_embedding = encode_texts(model, query_prepared, normalize=True)[0]

    scores = cosine_similarity([query_embedding], embeddings)[0]
    top_idx = np.argsort(scores)[::-1][:top_k]

    result = data.iloc[top_idx].copy()
    result["similarity_score"] = scores[top_idx]
    return result


def build_structured_matrix(data: pd.DataFrame):
    feature_cols = [c for c in PROFILE_DISTANCE_FEATURES if c in data.columns]
    scaler = StandardScaler()
    X = scaler.fit_transform(data[feature_cols])
    return X, feature_cols


def structured_recommend_similar(player_name: str, data: pd.DataFrame, X, top_k: int = 5) -> pd.DataFrame:
    matches = data.index[data["player_name"].str.lower() == player_name.lower()].tolist()
    if not matches:
        raise ValueError(f"Player '{player_name}' not found.")

    idx = matches[0]
    target_row = data.loc[idx]

    candidate_df = position_compatible_candidates(data, target_row)
    candidate_df = candidate_df[candidate_df.index != idx].copy()

    scores = cosine_similarity([X[idx]], X[candidate_df.index])[0]
    candidate_df["similarity_score"] = scores
    return candidate_df.sort_values("similarity_score", ascending=False).head(top_k)