# CampusMitra: College FAQ + Helper Agent

A small, grounded AI agent that answers student questions from college policy documents and performs deterministic attendance calculations.

> **Live Demo:** [_Add Streamlit Community Cloud URL after deployment_](https://campusmitra-3q7wtiqscpk3eqsxpf8kcm.streamlit.app/)

---

## Problem Statement

Students often waste time digging through long academic handbooks, fee notices, and placement guidelines to find simple answers (e.g., minimum attendance, condonation deadlines, or scholarship criteria) or calculating how many classes they can skip. CampusMitra solves this by retrieving answers strictly from official college documents—with source citations—and delegating attendance math to a deterministic Python tool.

---

## Architecture

```
Student Question
       │
       ▼
┌──────────────┐      tool_call       ┌─────────────────────────┐
│    Agent     │ ───────────────────► │  search_documents       │
│  (agent.py)  │                      │  (rag.py + index.npz)   │
│              │ ◄─────────────────── └─────────────────────────┘
│  LLMClient   │      excerpts/empty
│   (llm.py)   │                      ┌─────────────────────────┐
│              │ ───────────────────► │  attendance_calculator  │
│              │ ◄─────────────────── │  (tools.py)             │
└──────────────┘      exact math      └─────────────────────────┘
       │
       ▼
Grounded Answer + Sources + Steps (app.py)
```

---

## How It Works

1. **Retrieval (`rag.py`)**: Text-based `.txt` and `.pdf` files in `docs/` are split into overlapping word chunks (`size=400`, `overlap=80`), embedded with `all-MiniLM-L6-v2` (with a deterministic hashing fallback when offline), normalized, and stored in `data/index.npz`. Queries use NumPy dot-product cosine similarity with a minimum threshold (`0.30`).
2. **Tools (`tools.py`)**:
   - `search_documents`: Returns top-3 matching chunks formatted with `[source, page X]`, or `NO_RELEVANT_DOCUMENTS` if below threshold.
   - `attendance_calculator`: Validates `attended`, `total`, and `required_percent`, then computes current percentage and classes skippable or consecutive classes needed.
3. **Agent Loop (`agent.py`, `prompts.py`)**: Calls the LLM with tool schemas for up to `max_steps=5`, executes requested tools, feeds tool outputs/errors back to the LLM, and returns `AgentResult` with `answer`, `tool_calls`, `sources`, and `steps`.

---

## Documents Used (`docs/`)

Three realistic college policy text documents with checkable rules and numbers:
- `docs/attendance_and_exams.txt`: 75% minimum attendance, 65%–74% medical condonation (Rs. 1,500 fee, 7-day deadline), grading criteria, and backlog rules.
- `docs/fees_and_scholarships.txt`: B.Tech tuition (Rs. 1,45,000/year), fee deadlines (Aug 10 / Jan 10), late fee (Rs. 200/day), Merit Scholarship (8.5 CGPA, 80% attendance), and refund policy.
- `docs/placement_policy.txt`: 6.5 CGPA eligibility, Core vs. Dream (Rs. 8 LPA) offer rules, interview absence ban (3 drives), and PPO rules.

---

## Setup and Run

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env and set LLM_PROVIDER, LLM_MODEL, and LLM_API_KEY
```

Build the index (optional, `app.py` also builds it on first run if missing):
```bash
python -c "import rag; rag.build_index()"
```

Run the Streamlit app:
```bash
streamlit run app.py
```

Run unit tests:
```bash
python -m unittest discover -s tests -v
```

## Deploy to Streamlit Community Cloud

The GitHub repository is `akshita-s14/CampusMitra`, and the default branch is
`master`. The app entry point is `app.py`; dependencies are listed in the root
`requirements.txt`. The existing document index is committed at
`data/index.npz`.

1. Push the latest changes to GitHub:
   ```bash
   git push origin master
   ```
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with
   GitHub and select **Create app**.
3. Choose repository `akshita-s14/CampusMitra`, branch `master`, and main file
   path `app.py`.
4. In **Advanced settings**, choose Python 3.10 and add the following TOML
   secrets. Replace the placeholder with a valid Gemini API key:
   ```toml
   LLM_PROVIDER = "gemini"
   LLM_MODEL = "gemini-3.5-flash-lite"
   LLM_API_KEY = "your_api_key_here"
   ```
5. Deploy. The app URL appears when the build completes.

Never commit `.env` or paste a real API key into GitHub. If secrets are added
after deployment, update them in the app's settings and reboot the app. The app
has no sign-in feature, so do not enter private or sensitive personal data.

---

## Evaluation (`eval/`)

`eval/eval_set.json` contains **10 questions**:
- 5 single-document retrieval questions
- 2 attendance calculator questions (verified by hand)
- 2 out-of-scope questions (must be refused)
- 1 multi-document question

A question **passes** if **all** expected keywords appear in the answer (case-insensitive) **and** the expected tool was called (when specified).

Run the evaluation against your configured `.env` LLM:
```bash
python eval/run_eval.py --label baseline
```

| Run Label | Accuracy | Notes |
|---|---|---|
| `baseline` | _Run with live API key_ | `python eval/run_eval.py --label baseline` |
| `tuned` | _Run after prompt/chunk tuning_ | `python eval/run_eval.py --label tuned` |

> An offline harness smoke test (`python eval/run_eval.py --label smoke --offline`) uses `FakeLLMClient` only to verify the evaluation script and scoring logic; it does not measure live LLM accuracy.

---

## Design Decisions and Trade-offs

- **Why RAG, not stuffing all documents in the prompt?** Documents may exceed context limits, cost more tokens per query, and retrieval lets the UI show exact source documents and pages.
- **Why a calculator tool?** LLMs make arithmetic mistakes; deterministic Python code is reliable, exact, and unit-tested.
- **Why NumPy and not a vector database?** For a few hundred chunks, a NumPy matrix in `.npz` is simpler to build, inspect, and deploy with zero external services.
- **Why a similarity threshold?** Prevents confident hallucinated answers from irrelevant chunks and enables "I don't know" responses.
- **Why chunk overlap?** Ensures rules that span a chunk boundary remain retrievable.
- **Why temperature near 0 (`0.1`)?** Keeps answers factual and consistent.
- **Why `max_steps` (`5`)?** Prevents infinite tool-call loops and runaway API cost.
- **Why keep all provider code in `llm.py`?** Swapping LLM providers or models only requires changing `llm.py` and `.env`.

---

## Limitations

- Text-based `.pdf` and `.txt` files only (no OCR for scanned PDFs).
- Independent single-turn questions (no multi-turn conversation memory).
- Small document set; embeddings may miss heavily paraphrased queries.

## Future Scope

- Multi-turn conversation memory
- Cross-encoder reranking for retrieved chunks
- OCR pipeline for scanned PDFs
- Vector database / HNSW index (e.g., C++ HNSW from Your-OWN-AI) for large document collections
- User feedback button and scheduled re-indexing
