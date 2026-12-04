
from core.executor import execute_route


def run_baseline(user_input):
    """
    Runs every request using one fixed processing configuration.
    This serves as the baseline for comparison with NeuroRoute.
    """

    route = {
        "model": "qwen2.5:1.5b",
        "strategy": "advanced",
        "retrieval": False,
        "tools": [],
        "verification": False,
        "budget": "high",
        "description": "Fixed baseline pipeline",
        "modality": "text"
    }

    result = execute_route(
        user_input=user_input,
        route=route
    )

    return {
        "response": result.get("response", ""),
        "confidence": result.get("confidence"),
        "verification": result.get("verification"),
        "execution_status": result.get("execution_status")
    }
