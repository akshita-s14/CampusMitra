"""Agent loop orchestrating LLM tool calls and grounded responses."""

from dataclasses import dataclass, field
import json
import logging
import re
from typing import Any

import config
from llm import BaseLLMClient
from prompts import SYSTEM_PROMPT
from tools import Tool

logger = logging.getLogger(__name__)

_SOURCE_PATTERN = re.compile(r"^\[([^,\]]+),\s*page\s*(\d+)\]\s*(.+)$", re.DOTALL)


@dataclass
class AgentResult:
    """Structured output returned by Agent.ask()."""

    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    steps: int = 0


class Agent:
    """Tool-calling agent that grounds answers in college documents and tools."""

    def __init__(
        self,
        llm: BaseLLMClient,
        tools: list[Tool],
        max_steps: int = config.MAX_AGENT_STEPS,
    ) -> None:
        """Initialize the agent with an LLM client, tool list, and step limit."""
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.tool_schemas = [t.to_schema() for t in tools]
        self.max_steps = max_steps

    def ask(self, question: str) -> AgentResult:
        """Run the tool-calling loop for a single independent student question."""
        if not question or not question.strip():
            return AgentResult(answer="Please enter a question about college policies or attendance.")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question.strip()},
        ]
        tool_calls: list[dict[str, Any]] = []
        sources: list[dict[str, Any]] = []

        for step in range(1, self.max_steps + 1):
            resp = self.llm.chat(messages, tools=self.tool_schemas)
            action = self._extract_action(resp)

            if action["type"] == "tool_call":
                name, args = action["name"], action.get("args", {})
                result = self._execute_tool(name, args)
                tool_calls.append({"name": name, "args": args, "result": result})
                if name == "search_documents":
                    sources.extend(self._parse_sources(result))
                messages.append({"role": "assistant", "tool_call": action})
                messages.append({
                    "role": "tool",
                    "tool_call_id": action.get("id", "call_1"),
                    "name": name,
                    "content": result,
                })
                continue

            return AgentResult(
                answer=action.get("content", "").strip(),
                tool_calls=tool_calls,
                sources=self._dedupe_sources(sources),
                steps=step,
            )

        logger.warning("Agent reached max_steps=%d for question.", self.max_steps)
        return AgentResult(
            answer="I couldn't complete that within the step limit. Please try rephrasing or check with the college office.",
            tool_calls=tool_calls,
            sources=self._dedupe_sources(sources),
            steps=self.max_steps,
        )

    def _execute_tool(self, name: str, args: Any) -> str:
        """Run a named tool safely and return its string output or error."""
        tool = self.tools.get(name)
        if not tool:
            return f"ERROR: Unknown tool '{name}'."
        if not isinstance(args, dict):
            return f"ERROR: Tool arguments for '{name}' must be a JSON object."
        try:
            return tool.run(**args)
        except Exception as exc:
            logger.exception("Unhandled error in tool %s", name)
            return f"ERROR: Tool '{name}' failed: {exc}"

    def _extract_action(self, resp: dict[str, Any]) -> dict[str, Any]:
        """Handle native tool calls and JSON-formatted fallback text."""
        if resp.get("type") == "tool_call":
            return resp
        text = resp.get("content", "").strip()
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
        if cleaned.startswith("{") and cleaned.endswith("}"):
            try:
                parsed = json.loads(cleaned)
                if "action" in parsed:
                    return {
                        "type": "tool_call",
                        "id": "call_json",
                        "name": parsed["action"],
                        "args": parsed.get("args", {}),
                    }
                if "final_answer" in parsed:
                    return {"type": "text", "content": str(parsed["final_answer"])}
            except json.JSONDecodeError:
                pass
        return {"type": "text", "content": text}

    def _parse_sources(self, tool_output: str) -> list[dict[str, Any]]:
        """Extract structured {source, page, snippet} items from search output."""
        if not tool_output or tool_output in ("NO_RELEVANT_DOCUMENTS",) or tool_output.startswith("ERROR:"):
            return []
        found: list[dict[str, Any]] = []
        for block in tool_output.split("\n\n"):
            match = _SOURCE_PATTERN.match(block.strip())
            if match:
                snippet = match.group(3).strip()
                found.append({
                    "source": match.group(1).strip(),
                    "page": int(match.group(2)),
                    "snippet": snippet[:280] + ("..." if len(snippet) > 280 else ""),
                })
        return found

    def _dedupe_sources(self, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Remove duplicate (source, page) entries while preserving order."""
        seen: set[tuple[str, int]] = set()
        unique: list[dict[str, Any]] = []
        for item in sources:
            key = (item["source"], item["page"])
            if key not in seen:
                seen.add(key)
                unique.append(item)
        return unique
