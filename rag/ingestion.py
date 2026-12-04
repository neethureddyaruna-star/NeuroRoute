
import faiss
import numpy as np

from models.embeddings import generate_embeddings
from tools.document_reader import read_document


def chunk_text(text, chunk_size=500, overlap=100):
    """
    Splits document text into smaller overlapping chunks.
    """

    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end >= len(words):
            break

        start += chunk_size - overlap

    return chunks


def create_vector_index(chunks):
    """
    Converts text chunks into embeddings
    and stores them in a FAISS vector index.
    """

    if not chunks:
        raise ValueError("No text chunks provided.")

    embeddings = generate_embeddings(chunks)

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    # Normalized embeddings allow inner product
    # to measure cosine similarity.
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


def process_document(file_path, chunk_size=500, overlap=100):
    """
    Reads a document, splits it into chunks,
    generates embeddings, and creates a FAISS index.
    """

    text = read_document(file_path)

    chunks = chunk_text(
        text,
        chunk_size=chunk_size,
        overlap=overlap
    )

    if not chunks:
        raise ValueError(
            "The document contains no readable text."
        )

    index = create_vector_index(chunks)

    return {
        "chunks": chunks,
        "index": index,
        "total_chunks": len(chunks)
    }
