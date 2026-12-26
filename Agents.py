from dotenv import load_dotenv
load_dotenv()

import os
import requests

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient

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
