"""
Streamlit UI for the RAG Multi-Agent (Router -> Product / Policy / Both -> Supervisor).

Run from the project folder (same place as rag_setup.py, router.py, etc.):
    streamlit run app.py

NOTE: do NOT import main.py here. It contains an input() loop that runs on import.
"""
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

st.set_page_config(page_title="RAG Multi-Agent", page_icon="🤖", layout="wide")


# ---------------------------------------------------------------- setup
@st.cache_resource(show_spinner="Loading documents and building FAISS indexes...")
def load_retrievers():
    # rag_setup builds both FAISS indexes at import time, so cache it once.
    from rag_setup import product_retriever, policy_retriever
    return product_retriever, policy_retriever


@st.cache_resource
def get_llm():
    return ChatGroq(
        model=os.getenv("GROQ_MODEL"),
        temperature=0.1,
        api_key=os.getenv("GROQ_API_KEY"),
    )


def check_env():
    missing = [k for k in ("GROQ_API_KEY", "GROQ_MODEL") if not os.getenv(k)]
    if missing:
        st.error(
            f"Missing environment variable(s): {', '.join(missing)}. "
            "Create a file named `.env` (with the leading dot) in the project folder."
        )
        st.stop()


# ---------------------------------------------------------------- agent logic
def route_question(llm, question: str) -> str:
    prompt = f"""
    You are a router.
    Given the question, decide which knowledge base is most relevant.

    Options:
    - product -> API endpoints, features, technical usage.
    - policy -> pricing, limits, legal, rules.
    - both -> needs both product and policy info.

    Return EXACTLY one word: product, policy, or both.

    Question: {question}

    Answer (one word):
    """
    raw = llm.invoke(prompt).content.strip().lower()
    # Be tolerant if the model adds punctuation or extra words
    if "both" in raw:
        return "both"
    if "policy" in raw:
        return "policy"
    return "product"


def run_agent(llm, retriever, role: str, question: str):
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)
    prompt = f"""
    You are the {role}.
    Use ONLY the context below to answer the question.
    If the context is not enough, say you don't know.

    Context:
    {context}

    Question: {question}

    Answer:
    """
    return llm.invoke(prompt).content, docs


def answer_question(question: str, forced_route: str = "auto") -> dict:
    llm = get_llm()
    product_retriever, policy_retriever = load_retrievers()

    route = route_question(llm, question) if forced_route == "auto" else forced_route
    result = {"route": route, "product": None, "policy": None, "sources": {}, "answer": ""}

    if route in ("product", "both"):
        ans, docs = run_agent(llm, product_retriever, "Product Docs Agent", question)
        result["product"] = ans
        result["sources"]["Product docs"] = [d.page_content for d in docs]

    if route in ("policy", "both"):
        ans, docs = run_agent(llm, policy_retriever, "Policy Agent", question)
        result["policy"] = ans
        result["sources"]["Policy docs"] = [d.page_content for d in docs]

    if route == "both":
        merge_prompt = f"""
        You are a supervisor that combines two agent answers.

        Question:
        {question}

        Product Docs Answer:
        {result['product']}

        Policy Docs Answer:
        {result['policy']}

        Produce ONE clear, consistent final answer.
        If there is any conflict, choose the safest option and explain briefly.
        """
        result["answer"] = llm.invoke(merge_prompt).content
    else:
        result["answer"] = result["product"] if route == "product" else result["policy"]

    return result


# ---------------------------------------------------------------- UI
check_env()

with st.sidebar:
    st.title("⚙️ Settings")
    mode = st.selectbox(
        "Routing mode",
        ["auto", "product", "policy", "both"],
        help="'auto' lets the router LLM decide. Others force a specific agent.",
    )
    show_details = st.toggle("Show agent answers & sources", value=True)
    st.caption(f"Model: `{os.getenv('GROQ_MODEL')}`")
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown(
        "**How it works**\n\n"
        "1. Router picks `product`, `policy`, or `both`\n"
        "2. Agent(s) retrieve top-3 chunks from FAISS\n"
        "3. Supervisor merges answers when both are used"
    )

st.title("🤖 RAG Multi-Agent Assistant")
st.caption("Ask about product features/APIs or about pricing, limits and policies.")

# Load indexes up front so errors (e.g. missing data files) show clearly
try:
    load_retrievers()
except Exception as e:
    st.error(f"Could not build the knowledge bases: {e}")
    st.info("Make sure `data/product/product_docs.txt` and `data/policy/policy_docs.txt` exist.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

ROUTE_BADGE = {"product": "🛠️ Product", "policy": "📜 Policy", "both": "🔀 Product + Policy"}


def render_details(meta: dict):
    st.caption(f"Routed to: **{ROUTE_BADGE.get(meta['route'], meta['route'])}**")
    if not show_details:
        return
    if meta.get("route") == "both":
        with st.expander("Individual agent answers"):
            st.markdown("**Product agent**")
            st.write(meta["product"])
            st.markdown("**Policy agent**")
            st.write(meta["policy"])
    for name, chunks in meta.get("sources", {}).items():
        with st.expander(f"📚 Sources: {name} ({len(chunks)} chunks)"):
            for i, c in enumerate(chunks, 1):
                st.markdown(f"**Chunk {i}**")
                st.text(c)


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant" and m.get("meta"):
            render_details(m["meta"])

if question := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Routing and retrieving..."):
                res = answer_question(question, mode)
            st.markdown(res["answer"])
            render_details(res)
            st.session_state.messages.append(
                {"role": "assistant", "content": res["answer"], "meta": res}
            )
        except Exception as e:
            st.error(f"Something went wrong: {e}")
