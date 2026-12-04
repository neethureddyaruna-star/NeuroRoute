
import unittest
from unittest.mock import patch

from core.executor import execute_route


class TestNeuroRouteExecutor(unittest.TestCase):

    # TEST 1: Successful text execution
    @patch("core.executor.save_execution", return_value=101)
    @patch("core.executor.generate_response")
    @patch("core.executor.evaluate_confidence")
    @patch("core.executor.evaluate_response")
    @patch("core.executor.verify_response")
    def test_successful_text_execution(
        self,
        mock_verify,
        mock_quality,
        mock_confidence,
        mock_generate,
        mock_save
    ):
        route = {
            "complexity": "low",
            "model": "qwen2.5:1.5b",
            "strategy": "direct",
            "modality": "text",
            "verification": True,
            "retrieval": False,
            "tools": [],
            "budget": "low"
        }

        mock_generate.return_value = (
            "Artificial intelligence enables machines to perform tasks."
        )

        mock_confidence.return_value = {
            "confidence_score": 85,
            "confidence_level": "high"
        }

        mock_quality.return_value = {
            "quality_score": 90
        }

        mock_verify.return_value = {
            "verification_status": "passed",
            "verification_result": "The answer is acceptable."
        }

        result = execute_route(
            "Explain artificial intelligence.",
            route
        )

        self.assertEqual(
            result["response"],
            "Artificial intelligence enables machines to perform tasks."
        )

        self.assertEqual(
            result["initial_model"],
            "qwen2.5:1.5b"
        )

        self.assertEqual(
            result["selected_model"],
            "qwen2.5:1.5b"
        )

        self.assertFalse(result["retry_attempted"])
        self.assertFalse(result["retry_improved"])

        self.assertEqual(
            result["execution_status"],
            "completed"
        )

        self.assertEqual(
            result["verification"]["verification_status"],
            "passed"
        )

        self.assertEqual(result["database_record_id"], 101)

        self.assertEqual(
            result["database_logging_status"],
            "saved"
        )

        mock_generate.assert_called_once()
        mock_verify.assert_called_once()
        mock_save.assert_called_once()

    # TEST 2: Calculator tool execution
    @patch("core.executor.save_execution", return_value=102)
    @patch("core.executor.generate_response")
    @patch("core.executor.evaluate_confidence")
    @patch("core.executor.evaluate_response")
    @patch("core.executor.verify_response")
    @patch("core.executor.calculate")
    def test_calculator_tool_execution(
        self,
        mock_calculate,
        mock_verify,
        mock_quality,
        mock_confidence,
        mock_generate,
        mock_save
    ):
        route = {
            "complexity": "low",
            "model": "qwen2.5:1.5b",
            "strategy": "direct",
            "modality": "text",
            "verification": True,
            "retrieval": False,
            "tools": ["python"],
            "budget": "low"
        }

        mock_calculate.return_value = {
            "success": True,
            "result": 100
        }

        mock_generate.return_value = "The answer is 100."

        mock_confidence.return_value = {
            "confidence_score": 85,
            "confidence_level": "high"
        }

        mock_quality.return_value = {
            "quality_score": 90
        }

        mock_verify.return_value = {
            "verification_status": "passed",
            "verification_result": "Calculation result verified."
        }

        result = execute_route(
            "Calculate 25 * 4",
            route
        )

        mock_calculate.assert_called_once_with("25 * 4")

        self.assertIn(
            "Calculator result: 100",
            result["tool_results"]
        )

        self.assertEqual(
            result["response"],
            "The answer is 100."
        )

        self.assertEqual(
            result["execution_status"],
            "completed"
        )

        self.assertFalse(result["retry_attempted"])

        mock_generate.assert_called_once()
        mock_verify.assert_called_once()
        mock_save.assert_called_once()

    # TEST 3: Automatic model escalation
    @patch("core.executor.save_execution", return_value=103)
    @patch("core.executor.generate_response")
    @patch("core.executor.evaluate_confidence")
    @patch("core.executor.evaluate_response")
    @patch("core.executor.verify_response")
    def test_automatic_model_escalation(
        self,
        mock_verify,
        mock_quality,
        mock_confidence,
        mock_generate,
        mock_save
    ):
        route = {
            "complexity": "medium",
            "model": "qwen2.5:1.5b",
            "strategy": "reasoned",
            "modality": "text",
            "verification": True,
            "retrieval": False,
            "tools": [],
            "budget": "medium"
        }

        mock_generate.side_effect = [
            "Initial incomplete answer.",
            "Improved answer after escalation."
        ]

        mock_confidence.side_effect = [
            {
                "confidence_score": 30,
                "confidence_level": "low"
            },
            {
                "confidence_score": 85,
                "confidence_level": "high"
            }
        ]

        mock_quality.side_effect = [
            {"quality_score": 40},
            {"quality_score": 90}
        ]

        mock_verify.side_effect = [
            {
                "verification_status": "review_required",
                "verification_result": "The initial answer needs improvement."
            },
            {
                "verification_status": "passed",
                "verification_result": "The improved answer passed."
            }
        ]

        result = execute_route(
            "Explain how neural networks learn.",
            route
        )

        self.assertTrue(result["retry_attempted"])
        self.assertTrue(result["retry_improved"])

        self.assertEqual(
            result["initial_model"],
            "qwen2.5:1.5b"
        )

        self.assertEqual(
            result["retry_model"],
            "qwen2.5:3b"
        )

        self.assertEqual(
            result["selected_model"],
            "qwen2.5:3b"
        )

        self.assertEqual(
            result["response"],
            "Improved answer after escalation."
        )

        self.assertEqual(
            result["execution_status"],
            "completed_after_retry"
        )

        self.assertEqual(mock_generate.call_count, 2)
        self.assertEqual(mock_verify.call_count, 2)
        mock_save.assert_called_once()


if __name__ == "__main__":
    unittest.main()
