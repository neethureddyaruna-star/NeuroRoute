import unittest

from evaluation.benchmark import _latency_statistics


class TestLatencyStatistics(unittest.TestCase):

    def test_calculates_latency_statistics(self):
        result = _latency_statistics([2.0, 4.0, 6.0, 8.0])

        self.assertEqual(result["median_seconds"], 5.0)
        self.assertEqual(result["minimum_seconds"], 2.0)
        self.assertEqual(result["maximum_seconds"], 8.0)
        self.assertGreater(result["standard_deviation_seconds"], 0)

    def test_single_value(self):
        result = _latency_statistics([3.5])

        self.assertEqual(result["median_seconds"], 3.5)
        self.assertEqual(result["minimum_seconds"], 3.5)
        self.assertEqual(result["maximum_seconds"], 3.5)
        self.assertEqual(result["standard_deviation_seconds"], 0.0)

    def test_empty_values(self):
        result = _latency_statistics([])

        self.assertIsNone(result["median_seconds"])
        self.assertIsNone(result["minimum_seconds"])
        self.assertIsNone(result["maximum_seconds"])
        self.assertIsNone(result["standard_deviation_seconds"])


if __name__ == "__main__":
    unittest.main()
