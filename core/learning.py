
from database.db_manager import get_execution_history


MIN_EXECUTIONS = 5


def analyze_strategy_performance():
    """
    Analyze historical execution records
    and compare routing strategies.
    """

    history = get_execution_history(limit=1000)

    if not history:
        return {
            "message": "No execution history available.",
            "strategies": {}
        }

    performance = {}

    for record in history:
        complexity = record.get("complexity")
        strategy = record.get("strategy")

        if not complexity or not strategy:
            continue

        key = (complexity, strategy)

        if key not in performance:
            performance[key] = {
                "execution_count": 0,
                "total_quality": 0,
                "quality_count": 0,
                "total_time": 0,
                "time_count": 0
            }

        stats = performance[key]
        stats["execution_count"] += 1

        quality = record.get("quality_score")

        if quality is not None:
            stats["total_quality"] += quality
            stats["quality_count"] += 1

        execution_time = record.get("execution_time")

        if execution_time is not None:
            stats["total_time"] += execution_time
            stats["time_count"] += 1

    results = {}

    for (complexity, strategy), stats in performance.items():

        average_quality = (
            stats["total_quality"] / stats["quality_count"]
            if stats["quality_count"] else 0
        )

        average_time = (
            stats["total_time"] / stats["time_count"]
            if stats["time_count"] else 0
        )

        results.setdefault(complexity, {})

        results[complexity][strategy] = {
            "execution_count": stats["execution_count"],
            "average_quality": round(average_quality, 2),
            "average_time": round(average_time, 3)
        }

    return {
        "message": "Strategy performance analysis completed.",
        "strategies": results
    }


def recommend_strategy(complexity):
    """
    Recommend a historically successful strategy.

    Requires at least MIN_EXECUTIONS for each strategy.
    Quality is prioritized, with execution time as a tie-breaker.
    """

    analysis = analyze_strategy_performance()

    strategies = analysis["strategies"].get(
        complexity, {}
    )

    eligible = {
        name: stats
        for name, stats in strategies.items()
        if (
            stats["execution_count"] >= MIN_EXECUTIONS
            and stats["average_quality"] > 0
            and stats["average_time"] > 0
        )
    }

    if not eligible:
        return {
            "recommended_strategy": None,
            "reason": (
                f"Each strategy requires at least "
                f"{MIN_EXECUTIONS} executions with valid "
                "quality and timing data. Use the default router."
            )
        }

    best_strategy = max(
        eligible,
        key=lambda name: (
            eligible[name]["average_quality"],
            -eligible[name]["average_time"]
        )
    )

    return {
        "recommended_strategy": best_strategy,
        "reason": (
            "Selected using historical quality and execution time."
        ),
        "performance": eligible[best_strategy]
    }
