from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.task10_generation import generate_with_citation

st.set_page_config(page_title="DrugLaw RAG Chatbot", layout="wide")

st.title("DrugLaw RAG Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "sources_by_turn" not in st.session_state:
    st.session_state.sources_by_turn = []

for index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and index < len(st.session_state.sources_by_turn):
            sources = st.session_state.sources_by_turn[index]
            if sources:
                with st.expander("Source documents"):
                    for source_index, source in enumerate(sources, 1):
                        metadata = source.get("metadata", {})
                        title = metadata.get("title") or metadata.get("source", f"Source {source_index}")
                        score = float(source.get("score", 0.0))
                        st.markdown(f"**{source_index}. {title}** · score `{score:.3f}`")
                        st.caption(metadata.get("source_url") or metadata.get("path") or "")
                        st.write(source.get("content", "")[:900])

prompt = st.chat_input("Nhập câu hỏi về pháp luật ma túy hoặc tin tức liên quan")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.sources_by_turn.append([])
    with st.chat_message("user"):
        st.markdown(prompt)

    previous_turns = [
        f"{message['role']}: {message['content']}"
        for message in st.session_state.messages[-6:-1]
    ]
    memory_query = prompt
    if previous_turns:
        memory_query = "Conversation history:\n" + "\n".join(previous_turns) + f"\n\nCurrent question: {prompt}"

    with st.chat_message("assistant"):
        with st.spinner("Retrieving sources..."):
            result = generate_with_citation(memory_query)
        st.markdown(result["answer"])

        sources = result.get("sources", [])
        if sources:
            with st.expander("Source documents"):
                for source_index, source in enumerate(sources, 1):
                    metadata = source.get("metadata", {})
                    title = metadata.get("title") or metadata.get("source", f"Source {source_index}")
                    score = float(source.get("score", 0.0))
                    st.markdown(f"**{source_index}. {title}** · score `{score:.3f}`")
                    st.caption(metadata.get("source_url") or metadata.get("path") or "")
                    st.write(source.get("content", "")[:900])

    st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
    st.session_state.sources_by_turn.append(sources)
