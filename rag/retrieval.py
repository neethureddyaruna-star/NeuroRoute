
import numpy as np

from models.embeddings import generate_embeddings


def search_documents(query, chunks, index, top_k=3):
    """
    Searches the FAISS index and returns
    the most relevant document chunks.
    """

    if not query or not query.strip():
        return []

    if not chunks or index.ntotal == 0:
        return []

    query_embedding = generate_embeddings([query])

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    top_k = min(top_k, index.ntotal)

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            results.append({
                "text": chunks[idx],
                "similarity": float(score)
            })

    return results
