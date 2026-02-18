"""
Meeting Prep Agent - Complete Source Code
=========================================
LangGraph ReAct agent with: tavily_search, get_todays_events, get_current_date,
lookup_attendee_info; intelligent tool selection; memory (checkpointer + thread_id);
max steps guard (5); retry on LLM failure.

Requires: .env with OPENAI_API_KEY (optional: TAVILY_API_KEY)
Run: python meeting_prep_agent.py
"""

import operator
import json
import os
from typing import Annotated, Literal
from typing_extensions import TypedDict
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

from langgraph.graph import StateGraph, START
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

try:
    from tavily import TavilyClient
    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False
    TavilyClient = None

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
api_key = os.getenv("OPENAI_API_KEY")
tavily_key = os.getenv("TAVILY_API_KEY")
tavily_client = TavilyClient(api_key=tavily_key) if (tavily_key and TAVILY_AVAILABLE) else None

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    steps: Annotated[list, operator.add]
    final_answer: str


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool
def tavily_search(query: str) -> str:
    """Search the web for current information using Tavily API. Use for web searches."""
    if not tavily_client:
        return "Tavily API not available. Set TAVILY_API_KEY in .env and install tavily-python."
    try:
        response = tavily_client.search(query=query, max_results=5, search_depth="advanced")
        results = []
        if response.get("results"):
            for r in response["results"]:
                results.append(f"{r.get('title', '')}\n{r.get('content', '')[:200]}...\nSource: {r.get('url', '')}")
        return "\n\n".join(results) if results else f"No results for: {query}"
    except Exception as e:
        return f"Error searching: {str(e)}"


@tool
def get_todays_events() -> str:
    """Get today's calendar events. Use when the user asks about meetings or schedule."""
    today = datetime.now().strftime("%Y-%m-%d")
    events = [
        {"time": "10:00 AM", "title": "Team Standup", "attendees": ["Team"], "location": "Zoom"},
        {"time": "2:00 PM", "title": "Meeting with Marc Kligen about Langfuse Eval",
         "attendees": ["Marc Kligen (Langfuse)", "You"], "location": "Google Meet",
         "topic": "Langfuse Eval features and integration"},
        {"time": "4:30 PM", "title": "Product Review", "attendees": ["Product Team"], "location": "Conference Room A"},
    ]
    lines = [f"{today} - Today's Events:"]
    for e in events:
        lines.append(f"  {e['time']}: {e['title']} | Attendees: {', '.join(e['attendees'])} | {e['location']}")
        if "topic" in e:
            lines.append(f"    Topic: {e['topic']}")
    return "\n".join(lines)


@tool
def get_current_date() -> str:
    """Returns today's date and time. Use when the user asks for current date/time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def lookup_attendee_info(name: str) -> str:
    """Look up an attendee by name. Returns role, interests, past interactions. Use for meeting prep about a person."""
    attendee_db = {
        "Aki": {
            "name": "Aki", "role": "CEO",
            "interests": ["AI", "Startups"],
            "past_interactions": ["Met last week about UN project"],
        },
        "Marc Kligen": {
            "name": "Marc Kligen", "role": "Langfuse",
            "interests": ["Observability", "LLM Eval"],
            "past_interactions": ["Meeting scheduled about Langfuse Eval features and integration"],
        },
    }
    key = name.strip()
    if key in attendee_db:
        return json.dumps(attendee_db[key])
    return json.dumps({"error": "not found", "name": name, "message": "No attendee found with that name."})


tools = [tavily_search, get_todays_events, get_current_date, lookup_attendee_info]

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0) if api_key else None
llm_with_tools = llm.bind_tools(tools) if (llm and api_key) else None

# ---------------------------------------------------------------------------
# ReAct nodes (with retry)
# ---------------------------------------------------------------------------
MAX_STEPS = 5


def reasoner_node(state: AgentState) -> dict:
    messages = state.get("messages", [])
    if not messages:
        return {"messages": [AIMessage("I need a question to help with!")]}
    last_message = messages[-1]
    if state.get("final_answer"):
        return {}

    try:
        if isinstance(last_message, ToolMessage):
            clean_messages, tool_msgs, ai_with_tools, human_msg = [], [], None, None
            for msg in reversed(messages):
                if isinstance(msg, ToolMessage):
                    tool_msgs.insert(0, msg)
                elif isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                    ai_with_tools = msg
                    break
                elif isinstance(msg, HumanMessage) and human_msg is None:
                    human_msg = msg
            if human_msg and ai_with_tools and tool_msgs:
                clean_messages = [human_msg, ai_with_tools] + tool_msgs
            else:
                clean_messages = messages[-3:] if len(messages) >= 3 else messages

            response = None
            for attempt in range(2):
                try:
                    response = llm.invoke(clean_messages)
                    break
                except Exception as e:
                    if attempt == 0:
                        continue
                    final_answer = f"Based on tool results: {last_message.content}"
                    return {"messages": [AIMessage(final_answer)], "steps": [{"type": "reason", "content": "Generated from tool results."}], "final_answer": final_answer}
            if response is not None:
                return {"messages": [response], "steps": [{"type": "reason", "content": "Synthesizing final answer."}], "final_answer": response.content}

        else:
            response = None
            for attempt in range(2):
                try:
                    response = llm_with_tools.invoke(messages)
                    break
                except Exception as e:
                    if attempt == 0:
                        continue
                    err_msg = "Sorry, I encountered an error. Please try again."
                    return {"messages": [AIMessage(err_msg)], "final_answer": err_msg}
            if response is not None:
                if hasattr(response, "tool_calls") and response.tool_calls:
                    return {"messages": [response], "steps": [{"type": "reason", "content": response.content or "Calling a tool."}]}
                return {"messages": [response], "steps": [{"type": "reason", "content": "Generated final answer."}], "final_answer": response.content}
    except Exception as e:
        return {"messages": [AIMessage(f"Error: {str(e)}")], "final_answer": f"Error: {str(e)}"}


def tool_node(state: AgentState) -> dict:
    messages = state.get("messages", [])
    last_message = messages[-1] if messages else None
    if not last_message or not getattr(last_message, "tool_calls", None):
        return {}
    tool_map = {t.name: t for t in tools}
    tool_messages = []
    tool_steps = []
    for tc in last_message.tool_calls:
        name, args, call_id = tc["name"], tc["args"], tc["id"]
        if name in tool_map:
            try:
                result = tool_map[name].invoke(args)
                tool_messages.append(ToolMessage(content=str(result), tool_call_id=call_id))
                tool_steps.append({"type": "act", "tool": name, "args": args, "result": str(result)[:200]})
            except Exception as e:
                tool_messages.append(ToolMessage(content=f"Error: {e}", tool_call_id=call_id))
        else:
            tool_messages.append(ToolMessage(content=f"Unknown tool: {name}", tool_call_id=call_id))
    return {"messages": tool_messages, "steps": tool_steps} if tool_messages else {}


def should_continue(state: AgentState) -> Literal["tool_node", "__end__"]:
    if len(state.get("steps", [])) >= MAX_STEPS:
        return "__end__"
    if state.get("final_answer"):
        return "__end__"
    messages = state.get("messages", [])
    if messages:
        last = messages[-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tool_node"
    return "__end__"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
workflow = StateGraph(AgentState)
workflow.add_node("reasoner", reasoner_node)
workflow.add_node("tool_node", tool_node)
workflow.add_edge(START, "reasoner")
workflow.add_conditional_edges("reasoner", should_continue)
workflow.add_edge("tool_node", "reasoner")

memory = MemorySaver()
react_app = workflow.compile(checkpointer=memory)


def _mermaid_with_tools() -> str:
    """Build Mermaid diagram including the four tools as visible nodes."""
    return """---
config:
  flowchart:
    curve: linear
---
flowchart TD
    subgraph flow["ReAct flow"]
        __start__([Start])
        reasoner(reasoner)
        tool_node(tool_node)
        __end__([End])
        __start__ --> reasoner
        reasoner -->|"tool_calls"| tool_node
        reasoner -->|"final_answer"| __end__
        tool_node --> reasoner
    end

    tool_node -.->|"invokes"| tools_sub
    subgraph tools_sub["Tools"]
        tavily_search[tavily_search]
        get_todays_events[get_todays_events]
        get_current_date[get_current_date]
        lookup_attendee_info[lookup_attendee_info]
    end

    classDef default fill:#f2f0ff
    classDef first fill-opacity:0
    classDef last fill:#bfb6fc
"""


def save_graph_visualization(output_dir: str = ".") -> None:
    """Save graph as Mermaid text and PNG. Includes a version that lists all tools."""
    graph = react_app.get_graph()
    mermaid_path = os.path.join(output_dir, "agent_graph.mmd")
    png_path = os.path.join(output_dir, "agent_graph.png")
    mermaid_txt = graph.draw_mermaid()
    with open(mermaid_path, "w", encoding="utf-8") as f:
        f.write(mermaid_txt)
    print(f"Graph Mermaid source saved: {mermaid_path}")
    try:
        graph.draw_mermaid_png(output_file_path=png_path)
        print(f"Graph PNG saved: {png_path}")
    except Exception as e:
        print(f"PNG export skipped ({e}). View {mermaid_path} at https://mermaid.live")

    # Enhanced diagram with all tools listed
    tools_mmd_path = os.path.join(output_dir, "agent_graph_with_tools.mmd")
    tools_mermaid = _mermaid_with_tools()
    with open(tools_mmd_path, "w", encoding="utf-8") as f:
        f.write(tools_mermaid)
    print(f"Graph with tools Mermaid saved: {tools_mmd_path}")

    tools_png_path = os.path.join(output_dir, "agent_graph_with_tools.png")
    try:
        import base64
        try:
            from urllib.request import urlopen, Request
        except ImportError:
            from urllib2 import urlopen, Request
        payload = base64.urlsafe_b64encode(tools_mermaid.encode("utf-8")).decode("ascii").rstrip("=")
        url = f"https://mermaid.ink/img/{payload}?type=png"
        req = Request(url, headers={"User-Agent": "MeetingPrepAgent"})
        with urlopen(req, timeout=15) as resp:
            with open(tools_png_path, "wb") as f:
                f.write(resp.read())
        print(f"Graph with tools PNG saved: {tools_png_path}")
    except Exception as e:
        print(f"Tools PNG skipped ({e}). Open {tools_mmd_path} at https://mermaid.live to export PNG.")


# ---------------------------------------------------------------------------
# Tool selection verification
# ---------------------------------------------------------------------------
def _get_tools_used_in_result(result: dict) -> list[str]:
    """Return list of tool names used in this run (from steps)."""
    return [
        step["tool"] for step in result.get("steps", [])
        if step.get("type") == "act" and step.get("tool")
    ]


def verify_tool_selection(verbose: bool = True) -> bool:
    """
    Run four prompts designed to trigger each tool and check the agent selected
    the expected tool. Returns True if all four tools were correctly selected.
    """
    if not api_key or not llm_with_tools:
        if verbose:
            print("Skipping tool selection verification (no OPENAI_API_KEY).")
        return False

    checks = [
        ("get_current_date", "What is today's date and time?"),
        ("get_todays_events", "What meetings or events do I have today?"),
        ("lookup_attendee_info", "Tell me about Aki - role and interests."),
        ("tavily_search", "Search the web for the latest news about LangChain."),
    ]
    all_ok = True

    for expected_tool, query in checks:
        # Use a fresh thread per query so the agent sees only this prompt
        config = {"configurable": {"thread_id": f"verify_{expected_tool}_{id(query)}"}}
        state = {"messages": [HumanMessage(query)], "steps": [], "final_answer": ""}
        try:
            result = react_app.invoke(state, config=config)
            used = _get_tools_used_in_result(result)
            ok = expected_tool in used
            if not ok:
                all_ok = False
            if verbose:
                status = "OK" if ok else "FAIL"
                print(f"  [{status}] Query: \"{query[:50]}...\" -> expected {expected_tool}, used: {used}")
        except Exception as e:
            all_ok = False
            if verbose:
                print(f"  [FAIL] Query: \"{query[:50]}...\" -> expected {expected_tool}, error: {e}")

    if verbose:
        print("Tool selection verification: " + ("PASSED" if all_ok else "FAILED"))
    return all_ok


# ---------------------------------------------------------------------------
# Main (demo)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Generate graph visualization (no API key needed)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_graph_visualization(script_dir)
    print()

    if not api_key:
        print("Set OPENAI_API_KEY in .env to run the agent.")
        exit(1)

    # Verify agent selects among the four tools correctly
    print("Verification: Agent selects among four tools")
    print("-" * 60)
    verify_tool_selection(verbose=True)
    print()

    # -------------------------------------------------------------------------
    # Demo: Memory using the same thread_id
    # -------------------------------------------------------------------------
    memory_thread_id = "memory_demo_thread"
    memory_config = {"configurable": {"thread_id": memory_thread_id}}

    print("Demo: Memory using the same thread_id")
    print("=" * 60)

    # Turn 1: Ask who they're meeting today (agent will use get_todays_events)
    print("\n[Turn 1] User: \"Who am I meeting with today?\"")
    state1 = {"messages": [HumanMessage("Who am I meeting with today?")], "steps": [], "final_answer": ""}
    result1 = react_app.invoke(state1, config=memory_config)
    answer1 = result1.get("final_answer", "No answer")
    print(f"Agent: {answer1[:400]}{'...' if len(answer1) > 400 else ''}")

    # Turn 2: Same thread_id – follow-up that only makes sense with memory of turn 1
    print("\n[Turn 2] User: \"What is that person's role?\" (no name given – agent must remember)")
    state2 = {"messages": [HumanMessage("What is that person's role?")], "steps": [], "final_answer": ""}
    result2 = react_app.invoke(state2, config=memory_config)
    answer2 = result2.get("final_answer", "No answer")
    print(f"Agent: {answer2[:400]}{'...' if len(answer2) > 400 else ''}")

    print("\n" + "=" * 60)
    print("(Same thread_id used for both turns -> agent had conversation memory.)")
    print()

    # Optional: single-turn demo
    thread_id = "meeting_thread_001"
    config = {"configurable": {"thread_id": thread_id}}
    print("Meeting Prep Agent - Demo: Tell me about Aki.")
    print("=" * 60)
    state = {"messages": [HumanMessage("Tell me about Aki.")], "steps": [], "final_answer": ""}
    result = react_app.invoke(state, config=config)
    for i, step in enumerate(result.get("steps", []), 1):
        if step.get("type") == "reason":
            print(f"  Step {i} - REASON: {step.get('content', '')[:80]}")
        elif step.get("type") == "act":
            print(f"  Step {i} - ACT: {step.get('tool', '')}({step.get('args', {})})")
    print("=" * 60)
    print("FINAL ANSWER:")
    print(result.get("final_answer", "No answer"))
