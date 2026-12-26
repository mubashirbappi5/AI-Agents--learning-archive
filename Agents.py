from dotenv import load_dotenv
load_dotenv()

import os
import requests

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient
from rich import print
#key 


#Now create some tools 


#Weather tool 
@tool
def get_weather(city:str)->str:
    """Get current weather of a city"""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    responce =requests.get(url)
    data = responce.json()

    print("debug",data)
    if str(data.get("cod")) !="200":
        return f"Error:{data.get('massage','could not fetch weather')}"
    temp = data["main"]["temp"]
    desc=data["weather"][0]["description"]


    return f"Weather in {city}: {desc},{temp}"



# Tavily news tool 


Tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def get_news(city:str)->str:
    """get latest news about this city"""
    response = Tavily_client.search(
        query=f"Latest news in {city}",
        topic="news",
        time_range="week",
        max_results=5,
        include_answer=True
    )
    results = response.get("results",[])
    if not results:
        return f"No news found for {city}"

    news_list =[]

    for r in results:
        title = r.get("title","no title")
        url =r.get("url","")
        snippet = r.get("content","")

        news_list.append(f"-{title}\n {url}\n {snippet[:100]}....")


    return f"Latest news in {city}:\n\n"+"\n\n".join(news_list)





results =get_news.invoke("Dhaka")
print(results)



# model 


llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0.2,
    max_output_tokens=512
)



tools={
    "get_weather":get_weather,
    "get_news":get_news
}


llm_with_tools = llm.bind_tools([get_news,get_weather])


#Agnet loop 

messages =[]

print("city intellingence system")
print("type Exit or quit")

while True:
    user_input =input("You:")
    if user_input.lower()=="exit":
        break
    messages.append(HumanMessage(user_input))

    while True:
        result = llm_with_tools.invoke(messages)
        messages.append(result)

        if result.tool_calls:
            for tool_call in result.tool_calls:
                tool_name = tool_call['name']
                confirm = input(f"Agent want to call {tool_name} Approve (y/n)")

                if confirm.lower() != 'y':
                    print('tool call deniend and i cannot the latest info')
                    break

                tool_result =tools[tool_name].invoke(tool_call)
                messages.append(ToolMessage(
                    content=tool_result,
                    tool_call_id=tool_call['id'],

                ))
            continue

        else:
            print("final ans")
            print(result.content)    


