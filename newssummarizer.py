from dotenv import load_dotenv

load_dotenv()

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


search_tool = TavilySearchResults(max_results=5 )
llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.2, max_output_tokens=512)


prompt_template = ChatPromptTemplate.from_template(
    
    "You are a news summarizer. summarize the following news article in a concise and clear manner. "
    "The summary should be no more than 3 sentences long. "
    "You should also provide the main points of the article in bullet points. "
    "The output should be in the following format:\n\n"
    "Summary:\n{summary}\n\n"
    
)

chain = prompt_template | llm | StrOutputParser()




results = search_tool.run("latest news on artificial intelligence")

summary = chain.invoke({"summary": results})
print(summary)