from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI 
from langchain.tools import tool
from rich import print

@tool
def get_text_len(text:str)->int:
    """Return the number of the character in a given text"""
    return len(text)




llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.2, max_output_tokens=512)


#tool binding 


llm_with_tool= llm.bind_tools([get_text_len])


results = llm.invoke("hello")

print("-------------------------------")
results2 = llm_with_tool.invoke("hello")
print(results2)
