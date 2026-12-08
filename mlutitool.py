import json
import os

import requests
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

MAX_AGENT_STEPS = 8  # safety cap so a confused model can't loop forever

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def get_weather(city: str):
    url = f"https://wttr.in/{city}?format=%C+%t"
    response = requests.get(url, timeout=10)

    if response.status_code == 200:
        return f"The weather in {city} is {response.text}."

    return "Something went wrong"


def get_stock_price(symbol: str):
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")

    url = (
        f"https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE"
        f"&symbol={symbol}"
        f"&apikey={api_key}"
    )

    response = requests.get(url, timeout=10)

    if response.status_code != 200:
        return "Unable to fetch stock data."

    data = response.json()

    if "Global Quote" not in data or not data["Global Quote"]:
        return "Stock not found."

    quote = data["Global Quote"]

    return (
        f"Stock: {quote['01. symbol']}\n"
        f"Price: ${quote['05. price']}\n"
        f"Change: {quote['09. change']}\n"
        f"Change Percent: {quote['10. change percent']}"
    )


# NOTE ON SAFETY: run_command executes whatever string the model decides to
# pass to os.system(). That's a manageable risk when only you can type into
# this app. If you ever deploy this Streamlit app somewhere other people can
# reach (Streamlit Community Cloud, a shared server, etc.), anyone who can
# open the page can get arbitrary code execution on the host via a plain
# English request. Remove this tool, replace it with an allowlist of
# specific safe commands, or run the whole app in a locked-down sandbox
# before deploying it anywhere public.
def run_command(cmd: str):
    result = os.system(cmd)
    return result


available_tools = {
    "get_weather": get_weather,
    "run_command": run_command,
    "get_stock_price": get_stock_price,
}


SYSTEM_PROMPT = """
You are an intelligent AI assistant capable of using tools
to solve user queries.

Your working process is:
Plan -> Action -> Observe -> Output.

Your main responsibility is to understand the user's intent
and independently decide whether to use an available tool
or respond directly.

Tool selection rules:
- Carefully analyze the user's request.
- Decide whether the request requires one of the available tools.
- If a tool can help fulfill the request, select the most
  appropriate tool based on its functionality.
- Do not depend only on exact keywords. Understand the meaning
  and intent of the user's request.
- If no tool is required, respond directly.
- Never claim that an action was executed unless the tool
  was actually called and its result was received.
- If a tool fails, explain the failure honestly.

Execution rules:
- Follow the Plan -> Action -> Observe -> Output process.
- Perform one step at a time.
- After an action, wait for the tool observation.
- Use the observation to prepare the final answer.
- Follow the Output JSON Format strictly.

Output JSON Format:
{{
    "step": "string",
    "content": "string",
    "function": "function name when step is action",
    "input": "function input when step is action"
}}

Available Tools:
- "get_weather": Takes a city name and returns current weather.
- "run_command": Executes a Linux shell command on the server.
- "get_stock_price": Takes a stock ticker symbol and returns
  the latest stock price and market information.

Example:
User Query: What is the weather in New York?
Output: {{"step":"plan","content":"The user wants weather information."}}
Output: {{"step":"action","function":"get_weather","input":"New York"}}
Output: {{"step":"observe","output":"Weather result received."}}
Output: {{"step":"output","content":"The weather in New York is ..."}}

User Query: What is Apple's stock price?
Output: {{"step":"plan","content":"The user wants Apple's latest stock price."}}
Output: {{"step":"action","function":"get_stock_price","input":"AAPL"}}
Output: {{"step":"observe","output":"Stock result received."}}
Output: {{"step":"output","content":"Apple's latest stock price is ..."}}

"""


STEP_LABEL = {
    "plan": ("🧠", "plan"),
    "action": ("🛠️", "action"),
    "observe": ("👀", "observe"),
    "error": ("⚠️", "error"),
}


def render_step(container, step):
    """Write one trace step (plan/action/observe/error) into a container."""
    icon, label = STEP_LABEL.get(step["step"], ("", step["step"]))

    if step["step"] == "plan":
        container.markdown(f"{icon} **{label}** — {step['content']}")
    elif step["step"] == "action":
        container.markdown(f"{icon} **{label}** — `{step['function']}({step['input']!r})`")
    elif step["step"] == "observe":
        container.markdown(f"{icon} **{label}** — {step['output']}")
    elif step["step"] == "error":
        container.markdown(f"{icon} **{label}** — {step['content']}")


def run_agent(query: str, status):
    """Run the plan -> action -> observe -> output loop for one query.

    Streams each step into `status` as it happens and returns
    (trace, final_answer).
    """
    st.session_state.messages.append({"role": "user", "content": query})

    trace = []
    final_answer = None

    for _ in range(MAX_AGENT_STEPS):
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            response_format={"type": "json_object"},
            messages=st.session_state.messages,
        )

        content = response.choices[0].message.content
        st.session_state.messages.append({"role": "assistant", "content": content})

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            step = {"step": "error", "content": "The model returned something that wasn't valid JSON."}
            trace.append(step)
            render_step(status, step)
            break

        step_type = parsed.get("step")

        if step_type == "plan":
            step = {"step": "plan", "content": parsed.get("content")}
            trace.append(step)
            render_step(status, step)
            continue

        if step_type == "action":
            tool_name = parsed.get("function")
            tool_input = parsed.get("input")
            step = {"step": "action", "function": tool_name, "input": tool_input}
            trace.append(step)
            render_step(status, step)

            tool_fn = available_tools.get(tool_name)
            if not tool_fn:
                step = {"step": "error", "content": f"Unknown tool requested: {tool_name}"}
                trace.append(step)
                render_step(status, step)
                break

            output = tool_fn(tool_input)
            step = {"step": "observe", "output": output}
            trace.append(step)
            render_step(status, step)

            st.session_state.messages.append(
                {"role": "user", "content": json.dumps({"step": "observe", "output": output})}
            )
            continue

        if step_type == "output":
            final_answer = parsed.get("content")
            trace.append({"step": "output", "content": final_answer})
            break

        step = {"step": "error", "content": f"Unrecognised step: {step_type}"}
        trace.append(step)
        render_step(status, step)
        break
    else:
        step = {"step": "error", "content": "Stopped after too many steps without a final answer."}
        trace.append(step)
        render_step(status, step)

    return trace, final_answer


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Ask me anything!", page_icon="🤖", layout="centered")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
if "history" not in st.session_state:
    st.session_state.history = []  # [{query, trace, answer}, ...] for re-rendering on rerun

with st.sidebar:
    st.markdown("### Available tools")
    st.markdown("- 🌤️ **get_weather** — current weather for a city\n"
                "- 📈 **get_stock_price** — latest quote for a ticker\n"
                "- 💻 **run_command** — runs a shell command on the server")
    st.warning(
        "`run_command` runs whatever shell command the model decides on, "
        "with no allowlist or sandboxing. Keep this app local/private — "
        "don't deploy it somewhere strangers can reach it.",
        icon="⚠️",
    )
    if st.button("Reset conversation"):
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        st.session_state.history = []
        st.rerun()

st.title("Ask me anything! 🤖")
st.caption("weather · stock prices · shell commands")

# Replay past turns
for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["query"])
    with st.chat_message("assistant"):
        with st.expander("Reasoning", expanded=False):
            for step in turn["trace"]:
                render_step(st, step)
        st.write(turn["answer"] or "I couldn't reach a final answer for that one — try rephrasing?")

# New turn
query = st.chat_input("Ask about weather, a stock, or a command to run…")

if query:
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.status("Thinking…", expanded=True) as status:
            trace, answer = run_agent(query, status)
            status.update(label="Done", state="complete", expanded=False)

        if answer:
            st.write(answer)
        else:
            st.write("I couldn't reach a final answer for that one — try rephrasing?")

    st.session_state.history.append(
        {
            "query": query,
            "trace": [s for s in trace if s["step"] != "output"],
            "answer": answer,
        }
    )
