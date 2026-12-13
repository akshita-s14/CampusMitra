"""Tool definitions for CampusMitra: document search and attendance calculator."""

import logging
import math
from typing import Any

import rag

logger = logging.getLogger(__name__)


class Tool:
    """Base class for agent-callable tools."""

    name: str = ""
    description: str = ""
    parameters: dict[str, Any] = {}

    def run(self, **kwargs: Any) -> str:
        """Execute the tool and return a string result."""
        raise NotImplementedError

    def to_schema(self) -> dict[str, Any]:
        """Return JSON-schema tool definition for LLM function calling."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class SearchDocumentsTool(Tool):
    """Searches indexed college policy documents for relevant excerpts."""

    name = "search_documents"
    description = (
        "Search college rule and policy documents (attendance, exams, fees, "
        "scholarships, placements) for relevant excerpts."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query describing the policy or rule.",
            }
        },
        "required": ["query"],
    }

    def __init__(self, index_data: tuple[Any, Any, str] | None = None) -> None:
        """Optionally accept a preloaded RAG index tuple."""
        self._index_data = index_data

    def run(self, **kwargs: Any) -> str:
        """Search documents and return formatted excerpts or NO_RELEVANT_DOCUMENTS."""
        query = kwargs.get("query")
        if not isinstance(query, str) or not query.strip():
            return "ERROR: 'query' must be a non-empty string."
        try:
            results = rag.search(query.strip(), index_data=self._index_data)
        except Exception as exc:
            logger.exception("Document search failed")
            return f"ERROR: Document search failed: {exc}"
        if not results:
            return "NO_RELEVANT_DOCUMENTS"
        lines = [
            f"[{item['source']}, page {item['page']}] {item['text']}"
            for item in results
        ]
        return "\n\n".join(lines)


class AttendanceCalculatorTool(Tool):
    """Computes current attendance percentage and classes skippable or needed."""

    name = "attendance_calculator"
    description = (
        "Calculate current attendance percentage, how many classes can be skipped, "
        "or how many consecutive classes must be attended to reach a required percentage."
    )
    parameters = {
        "type": "object",
        "properties": {
            "attended": {
                "type": "integer",
                "description": "Number of classes attended so far.",
            },
            "total": {
                "type": "integer",
                "description": "Total number of classes held so far.",
            },
            "required_percent": {
                "type": "number",
                "description": "Required attendance percentage (default 75).",
            },
        },
        "required": ["attended", "total"],
    }

    def run(self, **kwargs: Any) -> str:
        """Validate inputs and compute attendance status."""
        err, parsed = self._parse_args(kwargs)
        if err:
            return err
        attended, total, required_percent = parsed
        current_pct = (attended / total) * 100.0
        r = required_percent / 100.0

        if current_pct >= required_percent:
            can_skip = max(0, math.floor(attended / r - total))
            return (
                f"Current attendance: {current_pct:.2f}% ({attended}/{total}). "
                f"You meet the {required_percent:g}% requirement and can skip up to "
                f"{can_skip} class(es)."
            )

        if r >= 1.0:
            return (
                f"Current attendance: {current_pct:.2f}% ({attended}/{total}). "
                f"It is impossible to recover to 100% attendance after missing classes."
            )

        needed = math.ceil((r * total - attended) / (1.0 - r))
        return (
            f"Current attendance: {current_pct:.2f}% ({attended}/{total}). "
            f"You need to attend {needed} consecutive class(es) to reach "
            f"{required_percent:g}%."
        )

    def _parse_args(
        self, kwargs: dict[str, Any]
    ) -> tuple[str | None, tuple[int, int, float]]:
        """Validate and coerce tool arguments, returning (error_msg, values)."""
        try:
            raw_att = kwargs.get("attended")
            raw_tot = kwargs.get("total")
            raw_req = kwargs.get("required_percent", 75)
            if isinstance(raw_att, bool) or isinstance(raw_tot, bool):
                return "ERROR: 'attended' and 'total' must be integers.", (0, 0, 75.0)
            attended = int(raw_att)
            total = int(raw_tot)
            required = float(raw_req)
        except (TypeError, ValueError):
            return "ERROR: Invalid numeric arguments for attendance_calculator.", (0, 0, 75.0)

        if total <= 0:
            return "ERROR: 'total' must be greater than 0.", (0, 0, 75.0)
        if attended < 0 or attended > total:
            return "ERROR: 'attended' must be between 0 and 'total'.", (0, 0, 75.0)
        if required <= 0 or required > 100:
            return "ERROR: 'required_percent' must be > 0 and <= 100.", (0, 0, 75.0)
        return None, (attended, total, required)
