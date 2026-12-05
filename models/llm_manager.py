import requests

OLLAMA_API_URL = 'http://localhost:11434/api/generate'
DEFAULT_MODEL = "qwen2.5:1.5b"
DEFAULT_NUM_PREDICT = 1024

_last_generation_metrics = None


def reset_last_generation_metrics():
    global _last_generation_metrics
    _last_generation_metrics = None


def get_last_generation_metrics():
    return _last_generation_metrics


def generate_response_with_metrics(
    prompt,
    model=DEFAULT_MODEL,
    num_predict=DEFAULT_NUM_PREDICT
):
    """Generate a response and capture Ollama token usage."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": num_predict}
    }

    try:
        response = requests.post(
            OLLAMA_API_URL,
            json=payload,
            timeout=180
        )
        response.raise_for_status()
        result = response.json()

        prompt_tokens = result.get("prompt_eval_count")
        generated_tokens = result.get("eval_count")

        return {
            "success": True,
            "response": result.get("response", "").strip(),
            "model": model,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "total_tokens": (
                prompt_tokens + generated_tokens
                if prompt_tokens is not None
                and generated_tokens is not None
                else None
            )
        }

    except requests.exceptions.ConnectionError:
        error = (
            "Error: Cannot connect to Ollama. "
            "Please make sure Ollama is running."
        )
    except requests.exceptions.Timeout:
        error = "Error: The model took too long to respond."
    except requests.exceptions.RequestException as exception:
        error = f"Error communicating with Ollama: {exception}"

    return {
        "success": False,
        "response": error,
        "model": model,
        "prompt_tokens": None,
        "generated_tokens": None,
        "total_tokens": None
    }


def generate_response(
    prompt,
    model=DEFAULT_MODEL,
    num_predict=DEFAULT_NUM_PREDICT
):
    """Backward-compatible plain-string response with saved metrics."""
    global _last_generation_metrics

    _last_generation_metrics = generate_response_with_metrics(
        prompt,
        model=model,
        num_predict=num_predict
    )

    return _last_generation_metrics["response"]
