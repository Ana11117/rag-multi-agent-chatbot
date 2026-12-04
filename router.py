import os
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq

llm = ChatGroq(
    model = os.getenv("GROQ_MODEL"),
    temperature = 0.1,
    api_key = os.getenv("GROQ_API_KEY")
)

def router(question:str)->str:
    prompt = f"""
    You are a router,
    Given the question, decide which knowledge base is most relevant.

    Options:
    - product ->  API endpoints, features, technical usuage. 
    - policy -> pricing, limits, legal, rules.
    - both -> needs both product and policy info.

    Return EXACTLY one word: product, policy, or both. 

    Question: {question}

    Answer(one word):
    """
    response = llm.invoke(prompt)
    return response.content.strip().lower()