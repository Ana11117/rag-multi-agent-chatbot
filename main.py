import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from router import router
from product_agent import product_agent
from policy_agent import policy_agent

load_dotenv()

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL"),
    temperature=0.1,
    api_key=os.getenv("GROQ_API_KEY")
)

def answer_question(question: str) -> str:

    route = router(question)
    print(f"Router decided: {route}")

    product_answer = ""
    policy_answer = ""

    if route == "product":
        product_answer = product_agent(question)
        return product_answer

    elif route == "policy":
        policy_answer = policy_agent(question)
        return policy_answer

    elif route == "both":
        product_answer = product_agent(question)
        policy_answer = policy_agent(question)

    else:
        product_answer = product_agent(question)
        return product_answer

    merge_prompt = f"""
    You are a supervisor that combines two agent answers.

    Question:
    {question}

    Product Docs Answer:
    {product_answer}

    Policy Docs Answer:
    {policy_answer}

    Produce ONE clear, consistent final answer.
    If there is any conflict, choose the safest option and explain briefly.
    """

    final_response = llm.invoke(merge_prompt)

    return final_response.content


while True:
    q = input("User: ")

    if q.lower() in ["exit", "quit"]:
        break

    answer = answer_question(q)

    print("Assistant:", answer, "\n")