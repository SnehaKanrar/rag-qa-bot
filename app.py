"""
STEP 3: STREAMLIT APP (the user-facing chat UI)
-------------------------------------------------
Run with: streamlit run app.py
"""

import os
import streamlit as st
from src.rag import generate_answer

st.set_page_config(page_title="Document Q&A Bot (RAG)", page_icon="📄")

st.title("📄 Document Q&A Bot")
st.caption("Ask questions about your uploaded documents — answers are grounded in the actual text, with sources cited.")

with st.sidebar:
    st.header("Setup")
    default_key = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
    if default_key:
        os.environ["GROQ_API_KEY"] = default_key
        st.success("API key loaded from app secrets.")
    else:
        api_key_input = st.text_input("Groq API Key", type="password", help="Get a free key at https://console.groq.com/keys")
        if api_key_input:
            os.environ["GROQ_API_KEY"] = api_key_inputs
    st.markdown("---")
    st.markdown("**How this works:**\n1. Your question is embedded\n2. Most relevant document chunks are retrieved\n3. Those chunks + your question are sent to the LLM\n4. Answer is generated with sources cited")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your documents...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not os.environ.get("GROQ_API_KEY"):
            st.error("Please enter your Groq API key in the sidebar first.")
        else:
            with st.spinner("Searching documents and generating answer..."):
                answer, sources = generate_answer(question)
                st.markdown(answer)
                if sources:
                    st.markdown("**Sources:** " + ", ".join(sources))
            st.session_state.messages.append({"role": "assistant", "content": answer})
