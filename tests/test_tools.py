"""Unit tests for tools.py."""

import unittest

from tools import AttendanceCalculatorTool, SearchDocumentsTool


class TestAttendanceCalculatorTool(unittest.TestCase):
    """Tests for AttendanceCalculatorTool edge cases and calculations."""

    def setUp(self) -> None:
        self.tool = AttendanceCalculatorTool()

    def test_already_above_required(self) -> None:
        out = self.tool.run(attended=36, total=40, required_percent=75)
        self.assertIn("90.00%", out)
        self.assertIn("skip up to 8", out)

    def test_below_required(self) -> None:
        out = self.tool.run(attended=28, total=40, required_percent=75)
        self.assertIn("70.00%", out)
        self.assertIn("8 consecutive", out)

    def test_exactly_at_required(self) -> None:
        out = self.tool.run(attended=30, total=40, required_percent=75)
        self.assertIn("75.00%", out)
        self.assertIn("skip up to 0", out)

    def test_total_zero(self) -> None:
        out = self.tool.run(attended=0, total=0, required_percent=75)
        self.assertTrue(out.startswith("ERROR:"))

    def test_attended_greater_than_total(self) -> None:
        out = self.tool.run(attended=45, total=40, required_percent=75)
        self.assertTrue(out.startswith("ERROR:"))

    def test_required_100_below(self) -> None:
        out = self.tool.run(attended=39, total=40, required_percent=100)
        self.assertIn("impossible", out.lower())


class TestSearchDocumentsTool(unittest.TestCase):
    """Basic validation test for SearchDocumentsTool."""

    def test_empty_query_returns_error(self) -> None:
        tool = SearchDocumentsTool()
        out = tool.run(query="   ")
        self.assertTrue(out.startswith("ERROR:"))


if __name__ == "__main__":
    unittest.main()
