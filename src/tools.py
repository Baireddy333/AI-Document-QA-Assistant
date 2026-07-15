"""
tools.py
--------
A small, beginner-friendly demonstration of "tool calling": giving the LLM
extra functions it can decide to invoke, instead of only answering from
retrieved document context. This is kept separate from the core RAG chain
so the main Q&A flow stays simple, but it shows the same LLM binding to
tools and choosing when to call them.
"""

import datetime

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from src import config


@tool
def get_current_date() -> str:
    """Return today's date. Useful for questions about 'today' or 'now'."""
    return datetime.date.today().isoformat()


@tool
def count_words(text: str) -> str:
    """Count the number of words in a piece of text."""
    return str(len(text.split()))


TOOLS = [get_current_date, count_words]


def run_tool_calling_demo(user_input: str):
    """
    Sends the user's message to an LLM that has tools bound to it.
    The model decides on its own whether a tool is needed, and if so,
    which one and with what arguments (basic tool-calling / function-calling).
    """
    llm = ChatOpenAI(
        model=config.OPENAI_MODEL,
        temperature=0,
        api_key=config.OPENAI_API_KEY,
    )
    llm_with_tools = llm.bind_tools(TOOLS)

    response = llm_with_tools.invoke(user_input)

    if not response.tool_calls:
        return response.content

    tool_map = {t.name: t for t in TOOLS}
    results = []
    for call in response.tool_calls:
        chosen_tool = tool_map[call["name"]]
        result = chosen_tool.invoke(call["args"])
        results.append(f"{call['name']}({call['args']}) -> {result}")

    return "Tool call(s) used:\n" + "\n".join(results)


if __name__ == "__main__":
    # Quick manual test
    print(run_tool_calling_demo("What's today's date?"))
    print(run_tool_calling_demo("How many words are in 'the quick brown fox'?"))
