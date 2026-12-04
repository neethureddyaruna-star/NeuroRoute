from pathlib import Path


def detect_modality(user_input="", file_path=None):
    """Detect whether the input is text, image, or audio."""

    if file_path:
        extension = Path(file_path).suffix.lower()

        image_extensions = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
        audio_extensions = [".wav", ".mp3", ".m4a", ".flac", ".ogg"]

        if extension in image_extensions:
            return {"modality": "image", "file_path": str(file_path)}

        if extension in audio_extensions:
            return {"modality": "audio", "file_path": str(file_path)}

    return {"modality": "text", "file_path": None}