
from core.executor import execute_route
from core.complexity import estimate_complexity
from core.cost_tracker import start_timer, stop_timer


STRATEGIES = [
    "direct",
    "reasoned",
    "advanced"
]


def evaluate_strategy(user_input, strategy):
    """
    Evaluate one strategy using the same model and user input.
    """

    route = {
        "model": "qwen2.5:1.5b",
        "strategy": strategy,
        "retrieval": False,
        "tools": [],
        "verification": False,
        "budget": "medium",
        "description": f"Strategy experiment: {strategy}",
        "modality": "text",
        "complexity": estimate_complexity(user_input)["complexity"]
    }

    start_time = start_timer()

    result = execute_route(
        user_input=user_input,
        route=route
    )

    elapsed_time = stop_timer(start_time)

    quality = result.get("quality") or {}

    confidence = result.get("confidence") or {}

    return {
        "strategy": strategy,
        "response": result.get("response", ""),
        "execution_time": elapsed_time,
        "quality_score": quality.get("quality_score", 0),
        "confidence_score": confidence.get("confidence_score", 0),
        "execution_status": result.get("execution_status", "unknown")
    }


def compare_strategies(user_input):
    """
    Run the same request using all available strategies
    and compare their performance.
    """

    results = []

    for strategy in STRATEGIES:
        print(f"Testing strategy: {strategy}")

        result = evaluate_strategy(
            user_input,
            strategy
        )

        results.append(result)

    successful_results = [
        result for result in results
        if result["execution_status"] == "completed"
    ]

    if not successful_results:
        return {
            "message": "No strategy completed successfully.",
            "results": results,
            "best_strategy": None
        }

    best_result = max(
        successful_results,
        key=lambda item: (
            item["quality_score"],
            -item["execution_time"]
        )
    )

    return {
        "message": "Strategy comparison completed.",
        "results": results,
        "best_strategy": best_result["strategy"],
        "selection_reason": (
            "Highest quality score, with execution time "
            "used as a tie-breaker."
        )
    }

