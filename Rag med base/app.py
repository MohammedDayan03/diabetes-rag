
import streamlit as st

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)
from langchain_classic.chains import create_retrieval_chain


# Page configuration
st.set_page_config(
    page_title="Healthcare RAG Assistant",
    page_icon="🩺"
)

st.title("🩺 Healthcare RAG Assistant")
st.write("Ask a question about the medical documents in the knowledge base.")


# Initialize embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# Load the existing Chroma database
@st.cache_resource
def load_vectorstore():
    return Chroma(
        persist_directory="./diabetes_chroma_db",
        embedding_function=embeddings
    )


vectorstore = load_vectorstore()

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


# Initialize LLM
llm = OllamaLLM(
    model="llama3.2"
)


# Create prompt
prompt = ChatPromptTemplate.from_template("""
You are a healthcare information assistant.

Answer using only the retrieved context.
If the context is insufficient, clearly say so.
Do not invent medical facts or provide a diagnosis.

Context:
{context}

Question:
{input}

Answer:
""")


# Create RAG chain
document_chain = create_stuff_documents_chain(
    llm,
    prompt
)

retrieval_chain = create_retrieval_chain(
    retriever,
    document_chain
)


# User input
question = st.text_input(
    "Enter your question:"
)

if st.button("Get Answer", type="primary"):
    if question.strip():
        with st.spinner("Searching medical documents..."):
            try:
                response = retrieval_chain.invoke({
                    "input": question
                })

                st.subheader("Answer")
                st.write(response["answer"])

                with st.expander("View retrieved sources"):
                    for i, doc in enumerate(
                        response["context"], start=1
                    ):
                        st.markdown(f"**Source {i}**")
                        st.write(doc.page_content)
                        st.caption(str(doc.metadata))

            except Exception as e:
                st.error(f"An error occurred: {e}")
    else:
        st.warning("Please enter a question.")
