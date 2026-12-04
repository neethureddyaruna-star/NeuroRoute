
from sentence_transformers import SentenceTransformer

# Lightweight embedding model suitable for our project
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_model = None


def get_embedding_model():
    """Load the embedding model only when needed."""
    global _model

    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)

    return _model


def generate_embeddings(texts):
    """Convert a list of text passages into numerical embeddings."""
    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings
