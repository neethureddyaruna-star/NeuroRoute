
import fitz
from pathlib import Path


def read_document(file_path):
    """
    Reads PDF and TXT documents.

    Returns extracted text as a string.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Document not found: {file_path}"
        )

    extension = path.suffix.lower()

    if extension == ".pdf":
        document = fitz.open(path)

        text = ""

        for page in document:
            text += page.get_text() + "\n"

        document.close()

        return text.strip()

    elif extension == ".txt":
        return path.read_text(
            encoding="utf-8"
        ).strip()

    else:
        raise ValueError(
            "Unsupported file format. Use PDF or TXT."
        )
