# RAG Multi-Agent Chatbot

A Retrieval-Augmented Generation (RAG) assistant that answers questions from two separate knowledge bases (**product docs** and **policy docs**). An LLM **router** decides which agent should answer, and a **supervisor** merges the answers when both are needed. Built with LangChain, Groq, FAISS and Streamlit.

The demo data is a fictional company, *Acme Analytics*, with API documentation and pricing/policy documents.

## Demo

**Router sends the question to both agents and the supervisor merges the answers**

![Both agents](docs/screenshot-both-agents.png)

**Policy question routed to the Policy agent only**

![Policy route](docs/screenshot-policy-route.png)

**Product question routed to the Product agent only**

![Product route](docs/screenshot-product-route.png)

Each answer shows which route was used, and the retrieved source chunks can be expanded to check where the answer came from.

## How it works

```
                    User question
                          |
                          v
                   +-------------+
                   |   Router    |  (LLM) -> product | policy | both
                   +-------------+
                  /       |       \
                 v        |        v
        +-------------+   |   +-------------+
        |Product Agent|   |   | Policy Agent|
        |  FAISS top-3|   |   |  FAISS top-3|
        +-------------+   |   +-------------+
                 \        |        /
                  v       v       v
                   +-------------+
                   | Supervisor  |  merges answers if route = both
                   +-------------+
                          |
                          v
                    Final answer
```

1. **Router:** a Groq LLM reads the question and returns `product`, `policy` or `both`.
2. **Agents:** each agent retrieves the top 3 chunks from its own FAISS index and answers using only that context. If the context isn't enough, it says it doesn't know.
3. **Supervisor:** when both agents are used, a final LLM call combines their answers into one response and chooses the safer option if they conflict.

## Tech stack

- **LLM:** Groq API (via `langchain-groq`)
- **Orchestration:** LangChain
- **Vector store:** FAISS
- **Embeddings:** Hugging Face `sentence-transformers/all-MiniLM-L6-v2`
- **Chunking:** `RecursiveCharacterTextSplitter` (chunk size 500, overlap 100)
- **UI:** Streamlit

## Project structure

```
.
├── app.py              # Streamlit UI
├── main.py             # Terminal version of the same pipeline
├── router.py           # LLM router
├── product_agent.py    # Product docs agent
├── policy_agent.py     # Policy agent
├── rag_setup.py        # Loads docs, chunks, embeds, builds FAISS indexes
├── requirements.txt
├── .env.example
└── data/
    ├── product/product_docs.txt
    └── policy/policy_docs.txt
```

## Run it locally

**1. Clone the repo and install dependencies**
```bash
git clone https://github.com/Anal1117/rag-multi-agent-chatbot.git
cd rag-multi-agent-chatbot
pip install -r requirements.txt
```

**2. Add your Groq API key**

Get a key from the [Groq console](https://console.groq.com), then copy the example file and fill it in:
```bash
copy .env.example .env      # Windows
# cp .env.example .env      # Mac / Linux
```
```
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```
You can use any chat model that Groq supports for `GROQ_MODEL`.

**3. Start the app**
```bash
streamlit run app.py
```
The first launch downloads the embedding model, so it takes a little longer.

**Terminal version:** `python main.py`

## Example questions

| Question | Expected route |
|---|---|
| What is the API rate limit? | Product |
| What does the Pro plan include? | Policy |
| Tell me about the data protection policy | Policy |
| I'm on the Free plan. How many events can I send, and what happens if I hit the rate limit? | Both |

## Features

- Route selector in the sidebar: automatic, or force product / policy / both
- Chat history in the session
- Shows the route chosen for each answer
- Expandable view of each agent's answer and the retrieved source chunks
- Clear error messages for a missing `.env` or missing data files

## Limitations and future work

- The demo knowledge base is small, so retrieval covers most of each document.
- Routing depends on one LLM call and can be wrong on ambiguous questions.
- Chat history is not passed to the agents, so follow-up questions are treated independently.
- Planned improvements: upload your own documents, conversation memory, source citations inside the answer text, and an evaluation set to measure routing and answer accuracy.

## Author

**Almas Banu D** | [GitHub](https://github.com/Anal1117) | [LinkedIn](https://linkedin.com/in/almas-banu-d-33417a395)
