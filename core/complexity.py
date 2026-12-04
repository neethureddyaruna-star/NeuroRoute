
import re


def estimate_complexity(user_input):
    """
    Estimates request complexity using multiple indicators.

    Returns:
        complexity: low, medium, or high
        score: numerical complexity score
        reasons: explanation for the classification
    """

    if not isinstance(user_input, str) or not user_input.strip():
        return {
            "complexity": "low",
            "score": 0,
            "reasons": ["Empty or invalid request"]
        }

    text = user_input.lower().strip()
    score = 0
    reasons = []

    # Rule 1: Request length
    words = text.split()
    word_count = len(words)

    if word_count > 100:
        score += 3
        reasons.append("Very long request")
    elif word_count > 30:
        score += 2
        reasons.append("Moderately long request")
    else:
        reasons.append("Short request")

    # Rule 2: Reasoning requirements
    high_complexity_keywords = [
        "analyze", "compare and evaluate",
        "critically assess", "optimize",
        "derive", "prove", "design an architecture",
        "research", "investigate", "benchmark",
        "trade-offs", "tradeoffs"
    ]

    medium_complexity_keywords = [
        "explain", "describe", "summarize",
        "compare", "difference", "why",
        "advantages", "disadvantages",
        "step by step", "how does",
        "how do", "evaluate"
    ]

    if any(keyword in text for keyword in high_complexity_keywords):
        score += 5
        reasons.append("Advanced reasoning detected")

    elif any(keyword in text for keyword in medium_complexity_keywords):
        score += 2
        reasons.append("Explanatory reasoning detected")

    # Rule 3: Multiple distinct tasks
    task_indicators = [
        "first", "second", "then",
        "additionally", "also",
        "step 1", "step 2",
        "finally", "in addition"
    ]

    task_count = sum(
        1 for indicator in task_indicators
        if indicator in text
    )

    if task_count >= 2:
        score += 3
        reasons.append("Multiple task indicators detected")

    # Rule 4: Technical subject matter
    technical_keywords = [
        "machine learning", "deep learning",
        "neural network", "algorithm",
        "database", "programming",
        "artificial intelligence",
        "python", "statistics",
        "probability", "computer science",
        "data structures", "software architecture"
    ]

    if any(keyword in text for keyword in technical_keywords):
        score += 2
        reasons.append("Technical subject detected")

    # Rule 5: Coding and computational requirements
    computational_keywords = [
        "write code", "debug", "implement",
        "run this code", "calculate",
        "solve this equation", "compute",
        "simulation", "algorithm implementation"
    ]

    if any(keyword in text for keyword in computational_keywords):
        score += 3
        reasons.append("Computational or coding task detected")

    # Rule 6: Explicit request for detailed output
    detail_keywords = [
        "in detail", "comprehensive",
        "thorough explanation",
        "with examples", "in depth"
    ]

    if any(keyword in text for keyword in detail_keywords):
        score += 1
        reasons.append("Detailed response requested")

    # Rule 7: Numerical or mathematical expressions
    if re.search(r"\d+\s*[\+\-\*/\^]\s*\d+", text):
        score += 2
        reasons.append("Mathematical expression detected")

    # Rule 8: Final classification
    if score <= 2:
        complexity = "low"

    elif score <= 6:
        complexity = "medium"

    else:
        complexity = "high"

    return {
        "complexity": complexity,
        "score": score,
        "reasons": reasons
    }
