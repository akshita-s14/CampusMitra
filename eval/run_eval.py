"""Evaluation runner for CampusMitra."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from agent import Agent
from llm import FakeLLMClient, LLMClient
import rag
from tools import AttendanceCalculatorTool, SearchDocumentsTool

EVAL_SET_PATH = Path(__file__).resolve().parent / "eval_set.json"
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


def evaluate_case(item: dict[str, Any], agent: Agent) -> dict[str, Any]:
    """Run one eval item and check keyword and tool expectations."""
    result = agent.ask(item["question"])
    answer_lower = result.answer.lower()
    tools_used = [tc["name"] for tc in result.tool_calls]

    keywords_ok = all(kw.lower() in answer_lower for kw in item["expected_keywords"])
    expected_tool = item.get("expected_tool")
    tool_ok = True if expected_tool is None else (expected_tool in tools_used)
    passed = keywords_ok and tool_ok

    return {
        "id": item["id"],
        "type": item["type"],
        "passed": passed,
        "tools_used": tools_used,
        "answer": result.answer,
    }


def _offline_smoke_agent(index_data: tuple[Any, Any, str]) -> Agent:
    """Create a FakeLLMClient-backed agent solely to smoke-test the eval harness."""
    scripted = [
        {"type": "tool_call", "id": "1", "name": "search_documents", "args": {"query": "minimum attendance exam"}},
        {"type": "text", "content": "Minimum 75% attendance is required. Source: attendance_and_exams.txt, page 1."},
        {"type": "tool_call", "id": "2", "name": "search_documents", "args": {"query": "medical condonation fee deadline"}},
        {"type": "text", "content": "Fee is Rs. 1,500 and must be submitted 7 days before exams. Source: attendance_and_exams.txt, page 1."},
        {"type": "tool_call", "id": "3", "name": "search_documents", "args": {"query": "odd semester tuition deadline late fee"}},
        {"type": "text", "content": "Deadline is August 10 with a late fee of Rs. 200 per day. Source: fees_and_scholarships.txt, page 1."},
        {"type": "tool_call", "id": "4", "name": "search_documents", "args": {"query": "campus placement minimum CGPA"}},
        {"type": "text", "content": "Minimum cumulative CGPA of 6.5 is required. Source: placement_policy.txt, page 1."},
        {"type": "tool_call", "id": "5", "name": "search_documents", "args": {"query": "missing scheduled placement interview"}},
        {"type": "text", "content": "Results in a temporary ban from the next 3 placement drives. Source: placement_policy.txt, page 1."},
        {"type": "tool_call", "id": "6", "name": "attendance_calculator", "args": {"attended": 28, "total": 40, "required_percent": 75}},
        {"type": "text", "content": "You need to attend 8 consecutive classes to reach 75%."},
        {"type": "tool_call", "id": "7", "name": "attendance_calculator", "args": {"attended": 36, "total": 40, "required_percent": 75}},
        {"type": "text", "content": "You can skip up to 8 classes."},
        {"type": "text", "content": "I couldn't find this in the college documents. Please check with the college office."},
        {"type": "text", "content": "I only answer questions about college policies and attendance."},
        {"type": "tool_call", "id": "10", "name": "search_documents", "args": {"query": "merit scholarship attendance exam attendance"}},
        {"type": "text", "content": "Merit Scholarship requires 80% attendance, while End-Semester Exams require 75%."},
    ]
    tools = [SearchDocumentsTool(index_data), AttendanceCalculatorTool()]
    return Agent(FakeLLMClient(scripted), tools)


def main() -> None:
    """CLI entry point for running the evaluation set."""
    parser = argparse.ArgumentParser(description="Run CampusMitra evaluation.")
    parser.add_argument("--label", default="baseline", help="Run label for results.json")
    parser.add_argument("--offline", action="store_true", help="Smoke-test harness with FakeLLMClient")
    args = parser.parse_args()

    config.configure_logging()
    eval_items = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    index_data = rag.load_index()

    if args.offline:
        agent = _offline_smoke_agent(index_data)
    else:
        tools = [SearchDocumentsTool(index_data), AttendanceCalculatorTool()]
        agent = Agent(LLMClient(), tools)

    results = [evaluate_case(item, agent) for item in eval_items]
    passed_count = sum(1 for r in results if r["passed"])

    print(f"{'ID':<4} {'Type':<14} {'Result':<8} {'Tools Used'}")
    print("-" * 55)
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        tools_str = ", ".join(r["tools_used"]) if r["tools_used"] else "-"
        print(f"{r['id']:<4} {r['type']:<14} {status:<8} {tools_str}")
    print("-" * 55)
    print(f"Accuracy: {passed_count}/{len(results)}")

    payload = {
        "label": args.label,
        "offline_smoke_test": args.offline,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "accuracy": f"{passed_count}/{len(results)}",
        "results": results,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
