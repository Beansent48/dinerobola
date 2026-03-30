from sentence_transformers import SentenceTransformer
from .config import MODEL_CANDIDATES, DEFAULT_EMBEDDING_MODEL


def resolve_model_name(model_key: str) -> str:
    if model_key in MODEL_CANDIDATES:
        return MODEL_CANDIDATES[model_key]
    return model_key


def prepare_texts_for_model(model_key: str, texts, mode: str = "passage"):
    texts = [str(t) for t in texts]

    if model_key.lower() == "e5":
        prefix = "query: " if mode == "query" else "passage: "
        return [prefix + t for t in texts]

    return texts


def load_embedding_model(model_key: str = "hf"):
    model_name = resolve_model_name(model_key)
    return SentenceTransformer(model_name)


def encode_texts(model, texts, normalize: bool = True):
    return model.encode(
        texts,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )