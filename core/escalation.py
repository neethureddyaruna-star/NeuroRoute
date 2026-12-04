
def decide_escalation(confidence, verification=None):
    """
    Decides whether NeuroRoute should accept,
    review, escalate, or stop processing an answer.

    Answers without a verification requirement can be
    provisionally accepted when confidence is at least 40.

    This is a routing policy, not a guarantee of factual accuracy.
    """

    if not confidence:
        return {
            "decision": "stop",
            "reason": "Confidence information is missing."
        }

    score = confidence.get("confidence_score", 0)

    verification_status = None

    if verification:
        verification_status = verification.get(
            "verification_status"
        )

    # Rule 1: Stop if no valid response is available.
    if score <= 0:
        return {
            "decision": "stop",
            "reason": "No reliable response was generated."
        }

    # Rule 2: Escalate if verification identifies a problem.
    if verification_status in ["review_required", "failed"]:
        return {
            "decision": "escalate",
            "reason": "Verification identified a problem."
        }

    # Rule 3: Escalate low-confidence answers.
    if score < 40:
        return {
            "decision": "escalate",
            "reason": "Confidence is too low."
        }

    # Rule 4: Accept answers that passed verification.
    if verification_status == "passed":
        return {
            "decision": "accept",
            "reason": "Verification passed."
        }

    # Rule 5: Accept provisionally when verification
    # was not requested.
    if verification is None:
        return {
            "decision": "accept",
            "reason": (
                "Confidence is sufficient for provisional "
                "acceptance; verification was not requested."
            )
        }

    # Rule 6: Keep inconclusive verification visible.
    return {
        "decision": "review",
        "reason": "Verification did not produce a clear verdict."
    }
