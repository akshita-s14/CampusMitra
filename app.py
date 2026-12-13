"""Streamlit web UI for CampusMitra."""

import logging

import streamlit as st

import config
from agent import Agent, AgentResult
from llm import LLMClient, LLMError
import rag
from tools import AttendanceCalculatorTool, SearchDocumentsTool

config.configure_logging()
logger = logging.getLogger(__name__)

EXAMPLE_QUESTIONS = [
    "What is the minimum attendance required for End-Semester Exams?",
    "I attended 28 of 40 classes. How many more must I attend to reach 75%?",
    "What is the fee and deadline for medical condonation?",
    "What is the Merit Scholarship CGPA and attendance requirement?",
    "What is the cafeteria menu today?",
]


@st.cache_resource
def get_index():
    """Load or build the document search index once per server session."""
    return rag.load_index()


def build_agent(index_data) -> Agent:
    """Construct the CampusMitra agent with search and calculator tools."""
    tools = [
        SearchDocumentsTool(index_data=index_data),
        AttendanceCalculatorTool(),
    ]
    return Agent(LLMClient(), tools)


def render_result(result: AgentResult) -> None:
    """Display the agent answer, sources expander, and steps expander."""
    st.markdown("### Answer")
    st.write(result.answer)

    with st.expander("Sources"):
        if not result.sources:
            st.write("No document sources used.")
        else:
            for src in result.sources:
                st.markdown(f"**{src['source']} (page {src['page']})**")
                st.caption(src["snippet"])

    with st.expander("Agent steps"):
        st.caption(f"Completed in {result.steps} step(s).")
        if not result.tool_calls:
            st.write("No tools were called.")
        else:
            for idx, tc in enumerate(result.tool_calls, start=1):
                st.markdown(f"**Step {idx}: `{tc['name']}`**")
                st.json(tc["args"])
                st.text(tc["result"])


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(page_title="CampusMitra", page_icon="🎓")
    st.title("CampusMitra")
    st.write("Ask questions about college rules or calculate your attendance.")

    try:
        index_data = get_index()
    except Exception as exc:
        logger.exception("Failed to load document index")
        st.error(f"Could not load college documents index: {exc}")
        return

    with st.sidebar:
        st.header("Example Questions")
        for idx, example in enumerate(EXAMPLE_QUESTIONS):
            if st.button(example, key=f"ex_{idx}", use_container_width=True):
                st.session_state["question_input"] = example

    question = st.text_input(
        "Your question",
        key="question_input",
        placeholder="e.g., What is the minimum attendance for exams?",
    )
    ask_clicked = st.button("Ask", type="primary")

    if ask_clicked or st.session_state.pop("auto_ask", False):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Thinking..."):
                try:
                    agent = build_agent(index_data)
                    result = agent.ask(question)
                    render_result(result)
                except LLMError as exc:
                    logger.error("LLM error: %s", exc)
                    st.error(f"Could not reach the AI model: {exc}")
                except Exception as exc:
                    logger.exception("Unexpected error during agent run")
                    st.error(f"Something went wrong: {exc}")

    st.divider()
    st.caption(
        "Answers come from college documents. Verify important details with the college office."
    )


if __name__ == "__main__":
    main()
