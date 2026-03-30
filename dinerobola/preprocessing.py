import numpy as np
import pandas as pd


COLUMN_ALIASES = {
    "full_name": "player_name",
    "name": "player_name",
    "player": "player_name",
    "position_main": "main_position",
    "position_secondary": "secondary_position",
    "scout_review": "scout_report",
    "goals_per_90": "goals_per90",
    "assists_per_90": "assists_per90",
    "shots_per_90": "shots_per90",
    "dribbles_per_90": "dribbles_completed_per90",
    "pass_accuracy_%": "pass_accuracy_pct",
    "tackles_per_90": "tackles_per90",
    "duels_won_per_90": "duels_won_per90",
    "duels_won_%": "duels_won_pct",
    "aerial_duels_won_%": "aerial_duels_won_pct",
    "xg_per_90": "xg_per90",
    "xa_per_90": "xa_per90",
}


TEXT_COLUMNS = [
    "player_name",
    "nationality",
    "dominant_foot",
    "main_position",
    "secondary_position",
    "scout_report",
]

NUMERIC_COLUMNS = [
    "age",
    "height_cm",
    "weight_kg",
    "minutes_played",
    "goals_per90",
    "assists_per90",
    "shots_per90",
    "dribbles_completed_per90",
    "pass_accuracy_pct",
    "tackles_per90",
    "duels_won_per90",
    "duels_won_pct",
    "aerial_duels_won_pct",
    "xg_per90",
    "xa_per90",
    "pace_rating",
    "technique_rating",
    "vision_rating",
    "finishing_rating",
    "defending_rating",
    "physicality_rating",
    "decision_making_rating",
    "work_rate_rating",
    "versatility_rating",
    "potential_rating",
]


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data.columns = [c.strip().lower() for c in data.columns]
    rename_map = {k: v for k, v in COLUMN_ALIASES.items() if k in data.columns}
    return data.rename(columns=rename_map)


def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    data = standardize_columns(df)

    for col in TEXT_COLUMNS:
        if col not in data.columns:
            data[col] = ""
        data[col] = data[col].fillna("").astype(str).str.strip()

    for col in NUMERIC_COLUMNS:
        if col not in data.columns:
            data[col] = 0.0
        data[col] = pd.to_numeric(data[col], errors="coerce")
        median_value = data[col].median()
        if np.isnan(median_value):
            median_value = 0.0
        data[col] = data[col].fillna(median_value)

    data["text_variant_a"] = data["scout_report"].fillna("").astype(str)

    data["text_variant_b"] = (
        "Main position: " + data["main_position"].astype(str) + ". "
        + "Secondary position: " + data["secondary_position"].astype(str) + ". "
        + "Dominant foot: " + data["dominant_foot"].astype(str) + ". "
        + "Age: " + data["age"].round(0).astype(int).astype(str) + ". "
        + "Goals per 90: " + data["goals_per90"].round(2).astype(str) + ". "
        + "Assists per 90: " + data["assists_per90"].round(2).astype(str) + ". "
        + "Minutes played: " + data["minutes_played"].round(0).astype(int).astype(str) + ". "
        + "Defending rating: " + data["defending_rating"].round(1).astype(str) + "/10. "
        + "Vision rating: " + data["vision_rating"].round(1).astype(str) + "/10. "
        + "Physicality rating: " + data["physicality_rating"].round(1).astype(str) + "/10. "
        + "Potential rating: " + data["potential_rating"].round(1).astype(str) + "/10. "
        + "Scout report: " + data["scout_report"].astype(str)
    )

    return data