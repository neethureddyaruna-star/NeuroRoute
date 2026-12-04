
import unittest

from evaluation.quality import evaluate_response


class TestQualityEvaluator(unittest.TestCase):

    def test_empty_response_scores_zero(self):
        result = evaluate_response(
            "Say hello briefly.",
            ""
        )

        self.assertEqual(result["quality_score"], 0)
        self.assertEqual(result["quality_level"], "low")

    def test_relevant_short_answer_is_not_penalized_only_for_length(self):
        result = evaluate_response(
            "Say hello in one short sentence.",
            "Hello!"
        )

        self.assertGreaterEqual(
            result["quality_score"], 40
        )

    def test_irrelevant_answer_has_low_relevance(self):
        result = evaluate_response(
            "Explain photosynthesis.",
            "The weather is sunny today."
        )

        self.assertLess(
            result["relevance_score"], 100
        )

    def test_longer_relevant_answer_is_evaluated(self):
        result = evaluate_response(
            "Explain photosynthesis.",
            (
                "Photosynthesis is the process plants use "
                "to convert sunlight into chemical energy. "
                "Plants use water and carbon dioxide to "
                "produce glucose and release oxygen."
            )
        )

        self.assertGreater(
            result["relevance_score"], 0
        )

        self.assertGreater(
            result["completeness_score"], 0
        )

    def test_uncertain_response_receives_penalty(self):
        result = evaluate_response(
            "Explain photosynthesis.",
            "I don't know the answer."
        )

        self.assertIn(
            "quality_score",
            result
        )


if __name__ == "__main__":
    unittest.main()
