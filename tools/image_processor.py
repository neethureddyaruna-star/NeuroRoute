
from PIL import Image
from pathlib import Path
import requests
import base64

OLLAMA_API_URL = "http://localhost:11434/api/generate"
VISION_MODEL = "moondream:latest"


def process_image(file_path):
    """
    Extracts basic image information.
    """

    path = Path(file_path)

    if not path.exists():
        return {
            "success": False,
            "error": f"Image not found: {file_path}"
        }

    try:
        with Image.open(path) as image:
            image_info = {
                "filename": path.name,
                "format": image.format,
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
                "size_bytes": path.stat().st_size
            }

            return {
                "success": True,
                "image_info": image_info
            }

    except Exception as error:
        return {
            "success": False,
            "error": f"Unable to process image: {error}"
        }


def describe_image(file_path, question="Describe this image."):
    """
    Uses Moondream to understand and describe an image.
    """

    path = Path(file_path)

    if not path.exists():
        return {
            "success": False,
            "error": f"Image not found: {file_path}"
        }

    try:
        with Image.open(path) as image:
            image.verify()

        with open(path, "rb") as image_file:
            image_base64 = base64.b64encode(
                image_file.read()
            ).decode("utf-8")

        payload = {
            "model": VISION_MODEL,
            "prompt": question,
            "images": [image_base64],
            "stream": False
        }

        response = requests.post(
            OLLAMA_API_URL,
            json=payload,
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        return {
            "success": True,
            "description": result.get("response", "").strip()
        }

    except Exception as error:
        return {
            "success": False,
            "error": f"Image understanding failed: {error}"
        }
