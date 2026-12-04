from rag_setup import product_retriever
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq

llm= ChatGroq(
    model=os.getenv("GROQ_MODEL"),
    temperature=0.1,
    api_key=os.getenv("GROQ_API_KEY")
)

def product_agent(question:str)->str:
    docs=product_retriever.invoke(question)
    context="\n\n".join(d.page_content for d in docs)

    prompt= f"""
    you are the product Docs Agent.
    Use ONLY the context below to answer the questions.
    If the context is not enough, Say you don't know.

    Context:
    {context}

    Question:{question}

    Answer:

"""
    response=llm.invoke(prompt)
    return response.content