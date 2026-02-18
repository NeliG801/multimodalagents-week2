# Meeting Prep Agent (Extended)

A LangGraph-based ReAct agent that helps prepare for meetings by combining calendar events, attendee information, web search, and conversation memory. This project extends a base Meeting Prep Agent with additional tools, intelligent tool selection, thread memory, safety guards, and retry logic.

---

## What Has Been Done

### Part 1 – New Tool: `lookup_attendee_info`

- **Tool:** `lookup_attendee_info(name: str)`  
  Looks up an attendee by name and returns structured information for meeting prep.
- **Return shape:** `name`, `role`, `interests` (list), `past_interactions` (list), returned as a JSON string for the agent to consume.
- **Registration:** The tool is registered alongside the existing tools so the agent has **four tools** in total:
  - `tavily_search` – web search (Tavily API)
  - `get_todays_events` – today’s calendar events
  - `get_current_date` – current date/time
  - `lookup_attendee_info` – attendee role, interests, and past interactions

### Part 2 – Intelligent Tool Selection

- The agent **automatically chooses the correct tool** from the user’s request.
- The reasoner uses the LLM with all tools bound (`llm_with_tools.invoke(messages)`). The model receives the conversation and tool schemas (from docstrings) and decides which tool to call.
- **Example mappings:**
  - “What meetings do I have today?” → `get_todays_events`
  - “What is today’s date?” → `get_current_date`
  - “Tell me about Aki.” → `lookup_attendee_info`
  - “Search about AI startups in Sri Lanka.” → `tavily_search`

### Part 3 – Memory (Same Thread)

- **Thread persistence:** The graph is compiled with a **checkpointer** (`MemorySaver()`), and runs use a fixed **thread_id** (e.g. `"meeting_thread_001"`) in the config so conversation state is preserved.
- **First run:** e.g. “Tell me about Aki.” → agent calls `lookup_attendee_info` and returns role, interests, and past interactions.
- **Second run (same thread):** e.g. “What were his interests again?” → agent **remembers** the conversation was about Aki and answers from memory without asking for clarification.
- Implemented by: `workflow.compile(checkpointer=MemorySaver())` and `react_app.invoke(state, config={"configurable": {"thread_id": "meeting_thread_001"}})`.

### Max Steps Guard

- A **maximum number of reasoning steps** (e.g. `max_steps = 5`) limits how many reasoner → tool → reasoner cycles can run.
- The router checks `len(steps) >= max_steps` and returns `"__end__"` to stop the graph, so execution **terminates safely** when the limit is exceeded (no infinite loops).

### Retry Mechanism (LLM Parse Failure)

- If an **LLM call fails** (e.g. output parsing or API error), the agent **retries the same call once**.
- If the retry also fails, the agent **does not crash**: it catches the exception and returns a safe fallback (e.g. an error message and a `final_answer`) so the graph ends cleanly and the user sees a clear outcome.

---

## Project Structure

- **`notebook.ipynb`** – Main Jupyter notebook: dependencies, imports, state definition, tools (including `lookup_attendee_info`), LLM setup, ReAct graph (reasoner + tool node + router), compile with checkpointer, and demo cells (including memory demo with a fixed thread_id).
- **`.env`** – Environment variables (e.g. `OPENAI_API_KEY`, optional `TAVILY_API_KEY`). Not committed; copy from `.env.example` if provided.
- **`venv/`** – Python virtual environment (create with `python -m venv venv`, activate with `.\venv\Scripts\Activate.ps1` on Windows).

---

## Setup

1. **Python:** Use Python 3.11+ (or the version used in the notebook).
2. **Virtual environment (recommended):**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. **Dependencies:** Install from the notebook (first cell) or run:
   ```bash
   pip install langgraph langchain-core langchain-openai langchain ipython python-dotenv tavily-python
   ```
4. **Environment variables:** Create a `.env` in the project root with at least:
   - `OPENAI_API_KEY` – required for the LLM.
   - `TAVILY_API_KEY` – optional; needed for `tavily_search` (web search). If missing, the tool returns a message that Tavily is not configured.

---

## How to Run

1. Open `notebook.ipynb` in Jupyter or Cursor/VS Code.
2. Run cells **in order from top to bottom** (Run Cell / Shift+Enter). Do not use “Debug Cell” to avoid debugger issues with Pydantic/LangChain.
3. Ensure the kernel uses the same Python environment where dependencies (and optionally the venv) are installed.
4. For the **memory demo**, run the first conversation cell (e.g. “Tell me about Aki.”) with the chosen thread_id, then run the second cell (“What were his interests again?”) with the **same** thread_id to see the agent use prior context.

---

## Technologies

- **LangGraph** – state graph, ReAct loop (reasoner + tool node), conditional edges, checkpointer.
- **LangChain** – `ChatOpenAI`, `@tool`, `AIMessage` / `HumanMessage` / `ToolMessage`, state types.
- **Tavily** – optional web search for the agent.
- **python-dotenv** – loading `OPENAI_API_KEY` and `TAVILY_API_KEY` from `.env`.

---

## Summary Table

| Feature | Description |
|--------|-------------|
| **Part 1** | New tool `lookup_attendee_info(name)`; four tools total. |
| **Part 2** | LLM-based tool selection from user query (no extra routing code). |
| **Part 3** | Checkpointer + fixed `thread_id` for conversation memory across turns. |
| **Max steps** | Configurable step limit; safe termination when exceeded. |
| **Retry** | One retry on LLM failure; graceful fallback to avoid system failure. |
