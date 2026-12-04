
import time


def start_timer():
    """Start measuring execution time."""
    return time.perf_counter()


def stop_timer(start_time):
    """Stop measuring and return elapsed time in seconds."""
    elapsed_time = time.perf_counter() - start_time
    return round(elapsed_time, 3)


def calculate_cost(elapsed_time, budget="low"):
    """
    Estimate computational cost using execution time.
    This is a relative estimate, not a monetary cost.
    """

    if elapsed_time < 2:
        cost_level = "low"
    elif elapsed_time < 10:
        cost_level = "medium"
    else:
        cost_level = "high"

    return {
        "execution_time_seconds": elapsed_time,
        "budget": budget,
        "estimated_cost_level": cost_level
    }
