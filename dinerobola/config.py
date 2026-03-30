from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "dataset.csv"

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

MODEL_CANDIDATES = {
    "hf": "BAAI/bge-base-en-v1.5",
    "bge": "BAAI/bge-base-en-v1.5",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "e5": "intfloat/e5-base-v2",
}

PROFILE_DISTANCE_FEATURES = [
    "age",
    "height_cm",
    "goals_per90",
    "assists_per90",
    "minutes_played",
    "pace_rating",
    "vision_rating",
    "finishing_rating",
    "defending_rating",
    "physicality_rating",
    "potential_rating",
]

RESULT_COLUMNS = [
    "player_name",
    "main_position",
    "secondary_position",
    "dominant_foot",
    "age",
    "height_cm",
    "goals_per90",
    "assists_per90",
    "minutes_played",
    "potential_rating",
    "pace_rating",
    "vision_rating",
    "finishing_rating",
    "defending_rating",
]