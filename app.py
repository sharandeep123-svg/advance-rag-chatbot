
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from src.rag_pipeline import rag_chain

# Page configuration
st.set_page_config(
    page_title="Advanced RAG Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Application title
st.title("🤖 Advanced Intent-Based RAG Chatbot")
st.caption("Ask questions about your documents or ask general questions.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:
    st.header("Chat Settings")
    st.write("Advanced Intent-Based RAG System")
    st.write("Available intents:")
    st.write("📄 Document Questions")
    st.write("🧠 Conversation History")
    st.write("🌐 General Questions")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
question = st.chat_input("Type your question here...")

if question:
    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Convert previous messages to LangChain messages
    chat_history = []

    for message in st.session_state.messages[:-1]:
        if message["role"] == "user":
            chat_history.append(
                HumanMessage(content=message["content"])
            )
        else:
            chat_history.append(
                AIMessage(content=message["content"])
            )

    # Generate chatbot response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer = rag_chain.invoke({
                    "input": question,
                    "chat_history": chat_history[-10:]
                })

                if not isinstance(answer, str):
                    answer = str(answer)

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error(f"Something went wrong: {e}")
