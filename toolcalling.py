
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from rich import print


# --------------------------------------------------
# 1. Define a custom tool
# --------------------------------------------------

@tool
def get_text_len(text: str) -> int:
    """Return the number of characters in a given text."""
    return len(text)


# --------------------------------------------------
# 2. Initialize the LLM
# --------------------------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0.2,
    max_output_tokens=512
)


# --------------------------------------------------
# 3. Bind tools to the LLM
# --------------------------------------------------

tools = [get_text_len]

llm_with_tools = llm.bind_tools(tools)


prompt = input("enter your text: ")

# --------------------------------------------------
# 4. Send a user message to the LLM
# --------------------------------------------------

messages = [
    HumanMessage(
        content=f"tell me number of the characters in this following text {prompt}"
    )
]

response = llm_with_tools.invoke(messages)

print("\n[bold blue]LLM Response:[/bold blue]")
print(response)


# --------------------------------------------------
# 5. Execute the requested tools
# --------------------------------------------------

for tool_call in response.tool_calls:

    # Extract the tool name and arguments
    tool_name = tool_call["name"]
    tool_args = tool_call["args"]
    tool_call_id = tool_call["id"]

    print(f"\n[bold yellow]Tool Name:[/bold yellow] {tool_name}")
    print(f"[bold yellow]Tool Arguments:[/bold yellow] {tool_args}")

    # Find the matching tool
    selected_tool = next(
        (tool for tool in tools if tool.name == tool_name),
        None
    )

    if selected_tool is None:
        raise ValueError(f"Unknown tool: {tool_name}")

    # Execute the tool with the provided arguments
    tool_result = selected_tool.invoke(tool_args)

    print(f"[bold green]Tool Result:[/bold green] {tool_result}")

    # Convert the tool output into a ToolMessage
    tool_message = ToolMessage(
        content=str(tool_result),
        tool_call_id=tool_call_id
    )

    messages.append(response)
    messages.append(tool_message)


# --------------------------------------------------
# 6. Send tool results back to the LLM
# --------------------------------------------------

final_response = llm_with_tools.invoke(messages)

print("\n[bold green]Final AI Response:[/bold green]")
print(final_response.text)
