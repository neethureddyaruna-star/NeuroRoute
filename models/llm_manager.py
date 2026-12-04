
import requests


OLLAMA_API_URL = "http://localhost:11434/api/generate"

DEFAULT_MODEL = "qwen2.5:1.5b"
DEFAULT_NUM_PREDICT = 1024


def generate_response(
    prompt,
    model=DEFAULT_MODEL,
    num_predict=DEFAULT_NUM_PREDICT
):
    """
    Sends a prompt to a local Ollama model.

    Args:
        prompt: Input instructions or question.
        model: Ollama model name.
        num_predict: Maximum number of generated tokens.

    Returns:
        Generated response as a string.
    """

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": num_predict
        }
    }

    try:
        response = requests.post(
            OLLAMA_API_URL,
            json=payload,
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        return result.get("response", "").strip()

    except requests.exceptions.ConnectionError:
        return (
            "Error: Cannot connect to Ollama. "
            "Please make sure Ollama is running."
        )

    except requests.exceptions.Timeout:
        return "Error: The model took too long to respond."

    except requests.exceptions.RequestException as error:
        return f"Error communicating with Ollama: {error}"
