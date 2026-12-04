
import unittest
from unittest.mock import patch

from core.complexity import estimate_complexity
from core.router import select_route


class TestNeuroRoute(unittest.TestCase):

    def test_simple_request(self):
        prompt = "Hi, how are you?"
        route = select_route(
            estimate_complexity(prompt),
            user_input=prompt
        )

        self.assertEqual(route["strategy"], "direct")
        self.assertEqual(route["budget"], "low")
        self.assertFalse(route["verification"])
        self.assertEqual(route["model"], "qwen2.5:1.5b")

    def test_calculation_request(self):
        prompt = "Calculate 125 * 48."
        route = select_route(
            estimate_complexity(prompt),
            user_input=prompt
        )

        self.assertIn("python", route["tools"])

    def test_document_retrieval(self):
        prompt = "Answer questions based on the uploaded PDF document."
        route = select_route(
            estimate_complexity(prompt),
            user_input=prompt
        )

        self.assertTrue(route["retrieval"])

    def test_medium_complexity(self):
        prompt = "Explain how neural networks work."

        with patch(
            "core.router.recommend_strategy",
            return_value={"recommended_strategy": None}
        ):
            route = select_route(
                estimate_complexity(prompt),
                user_input=prompt
            )

        self.assertEqual(route["strategy"], "reasoned")
        self.assertTrue(route["verification"])
        self.assertEqual(route["model"], "qwen2.5:1.5b")

    def test_high_complexity_model_selection(self):
        with patch(
            "core.router.recommend_strategy",
            return_value={"recommended_strategy": None}
        ):
            route = select_route(
                {"complexity": "high"},
                user_input="Analyze and compare complex neural network architectures."
            )

        self.assertEqual(route["complexity"], "high")
        self.assertEqual(route["model"], "qwen2.5:3b")
        self.assertEqual(route["strategy"], "advanced")
        self.assertTrue(route["verification"])

    def test_image_modality(self):
        route = select_route(
            {"complexity": "low"},
            modality="image"
        )

        self.assertEqual(route["modality"], "image")
        self.assertEqual(route["strategy"], "multimodal")

    def test_audio_modality(self):
        route = select_route(
            {"complexity": "low"},
            modality="audio"
        )

        self.assertEqual(route["modality"], "audio")
        self.assertEqual(route["strategy"], "multimodal")

    def test_invalid_complexity(self):
        with self.assertRaises(ValueError):
            select_route({"complexity": "unknown"})


if __name__ == "__main__":
    unittest.main()
