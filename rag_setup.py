from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

product_docs = TextLoader(
    "data/product/product_docs.txt",
    encoding="utf-8"
).load()

policy_docs = TextLoader(
    "data/policy/policy_docs.txt",
    encoding="utf-8"
).load()

splitter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=100)
product_chunks=splitter.split_documents(product_docs)
policy_chunks=splitter.split_documents(policy_docs)

embeddings=HuggingFaceBgeEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
product_db=FAISS.from_documents(product_chunks,embeddings)
policy_db=FAISS.from_documents(policy_chunks,embeddings)

product_retriever=product_db.as_retriever(search_kwargs={"k":3})
policy_retriever=policy_db.as_retriever(search_kwargs={"k":3})
