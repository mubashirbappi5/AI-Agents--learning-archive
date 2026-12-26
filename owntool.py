from langchain.tools import tool

@tool
def get_greeting(name: str) -> str:
    """Returns a greeting message for the given name."""
    return f"Hello, {name}! Welcome to the news summarizer tool."




result =get_greeting.invoke({
    "name":"bappi",

}) 

print(result)
print(get_greeting.name)
print(get_greeting.description)
print(get_greeting.args)