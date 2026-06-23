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
    You are an helpfull AI Assistant who is specialized in resolving user query.
    You work on start, plan, action, observe mode.

    For the given user query and available tools, plan the step by step execution, based on the planning,
    select the relevant tool from the available tool. and based on the tool selection you perform an action to call the tool.

    Wait for the observation and based on the observation from the tool call resolve the user query.

    Rules:
    - Follow the Output JSON Format.
    - Always perform one step at a time and wait for next input
    - Carefully analyse the user query
    - Don't do all steps one at a time, go one by one, step by step response

    Output JSON Format:
    {{
        "step": "string",
        "content": "string",
        "function": "The name of function if the step is action",
        "input": "The input parameter for the function",
    }}

    Available Tools:
    - "get_weather": Takes a city name as an input and returns the current weather for the city
    - "run_command": Takes linux command as a string and executes the command and returns the output after executing it.
    - "get_stock_price": Takes a stock ticker symbol (e.g., AAPL, TSLA, MSFT) as input and returns the latest stock price and market information.

    Example:
    User Query: What is the weather of new york?
    Output: {{ "step": "plan", "content": "The user is interseted in weather data of new york" }}
    Output: {{ "step": "plan", "content": "From the available tools I should call get_weather" }}
    Output: {{ "step": "action", "function": "get_weather", "input": "new york" }}
    Output: {{ "step": "observe", "output": "12 Degree Cel" }}
    Output: {{ "step": "output", "content": "The weather for new york seems to be 12 degrees." }}

    User Query: What is the stock price of Apple?
    Output:{"step":"plan","content":"The user wants the latest stock price."}
    Output:{"step":"plan","content":"I should call get_stock_price."}
    Output:{"step":"action","function":"get_stock_price","input":"AAPL"}
    Output:{"step":"observe","output":"Price: $215.42"}
    Output:{"step":"output","content":"Apple's current stock price is $215.42."}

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
            model="llama-3.3-70b-versatile",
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