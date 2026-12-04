
def evaluate_confidence(response, tool_results=None, retrieved_context=None):
    """
    Estimates answer confidence using available evidence.

    This is a preliminary heuristic, not a calibrated
    probability that the answer is correct.
    """

    score = 0
    reasons = []

    # Rule 1: Check whether the model generated a response.
    if response and response.strip():
        score += 40
        reasons.append("A response was generated.")
    else:
        reasons.append("The response is empty.")

    # Rule 2: Check whether supporting tool results are available.
    if tool_results:
        score += 30
        reasons.append("Supporting tool results are available.")

    # Rule 3: Check whether document context is available.
    if retrieved_context:
        score += 20
        reasons.append("Document context is available.")

    # Rule 4: Detect uncertainty in the response.
    uncertain_phrases = [
        "i am not sure",
        "i'm not sure",
        "i don't know",
        "i do not know",
        "i cannot determine",
        "i can't determine",
        "not enough information",
        "unable to verify",
        "i am uncertain",
        "i'm uncertain"
    ]

    if response:
        text = response.lower()

        if any(phrase in text for phrase in uncertain_phrases):
            score -= 20
            reasons.append("The response expresses uncertainty.")

    # Rule 5: Keep the score between 0 and 100.
    score = max(0, min(score, 100))

    # Rule 6: Assign a confidence level.
    if score >= 70:
        level = "high"
    elif score >= 40:
        level = "medium"
    else:
        level = "low"

    return {
        "confidence_score": score,
        "confidence_level": level,
        "reasons": reasons
    }

