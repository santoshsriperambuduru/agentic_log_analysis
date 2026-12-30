"""Streamlit interface for asking questions about dataset request logs."""

from __future__ import annotations

import json
from collections import deque

import streamlit as st

from log_rag.agent import create_agent
from log_rag.database import (
    append_conversation_message,
    clear_conversation_messages,
    get_db_path,
    get_request,
    initialize_database,
    list_conversation_messages,
    list_rag_chunks,
    save_solution,
)
from log_rag.mcp_client import MCPDatabaseClient
from log_rag.memory import ConversationMemory, LONG_TERM_MEMORY
from log_rag.retrieval import HybridRetriever


st.set_page_config(page_title="Request Log Analyst", page_icon="🔎", layout="wide")

initialize_database()
database_path = str(get_db_path())

for chunk in list_rag_chunks(database_path):
    if chunk["kind"] == "solution":
        metadata = json.loads(chunk["metadata_json"])
        LONG_TERM_MEMORY.put(
            f"solution:{chunk['request_id']}",
            {
                "request_id": chunk["request_id"],
                "status": metadata["status"],
                "content": chunk["content"].split("): ", 1)[-1],
            },
        )

persisted_history = list_conversation_messages(database_path)
st.session_state.conversation_memory = ConversationMemory(
    messages=deque(persisted_history)
)
st.session_state.chat_history = persisted_history
if "retriever" not in st.session_state:
    st.session_state.retriever = HybridRetriever(
        list_rag_chunks(database_path),
        db_path=database_path,
    )
if "mcp_client" not in st.session_state:
    st.session_state.mcp_client = MCPDatabaseClient(database_path)

agent = create_agent(
    retriever=st.session_state.retriever,
    mcp_client=st.session_state.mcp_client,
    memory=st.session_state.conversation_memory,
    long_term_memory=LONG_TERM_MEMORY,
    db_path=database_path,
)

st.title("🔎 Request Log Analyst")
st.caption(
    "Ask about dataset uploads and edits. Answers use BM25 + Chroma vector retrieval; exact lookups "
    "and aggregate counts fall back to the local MCP database server."
)
st.subheader("Ask a question")
with st.form("question_form", clear_on_submit=True):
    question = st.text_input(
        "Question about a request or dataset",
        placeholder="For example: Why did request 2 fail?",
    )
    ask_question = st.form_submit_button("Ask")

with st.sidebar:
    st.subheader("Try a question")
    st.markdown(
        "- What happened to request 2?\n"
        "- Why did request 2 fail?\n"
        "- How many requests failed for dataset rds_db.test1?"
    )
    st.caption(
        "Questions, relevant conversation history, and retrieved log context are sent to OpenAI."
    )
    st.caption(
        "Conversation history is shared across app sessions and saved in SQLite."
    )
    st.divider()
    st.caption(f"SQLite database: `{get_db_path().name}`")
    st.caption("Vector database: local Chroma (`VECTOR_DB_PATH` can override its location)")
    st.caption("Mock data: 1,000 request records")
    if st.button("Clear shared conversation history"):
        clear_conversation_messages(database_path)
        st.session_state.chat_history = []
        st.session_state.conversation_memory = ConversationMemory()
        st.rerun()

for turn in st.session_state.chat_history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

if ask_question and question.strip():
    st.session_state.chat_history.append({"role": "user", "content": question})
    append_conversation_message("user", question, database_path)
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching logs and generating an answer..."):
                result = agent.answer(question)
        except RuntimeError as error:
            response = f"Answer generation failed: {error}"
            st.error(response)
        else:
            response = result["answer"]
            st.markdown(response)
            st.caption(f"Source: {result['source']} · Generated with OpenAI")
            if result["solution_saved"]:
                st.caption(
                    "The recommendation was generated from the evidence and "
                    "added to the structured RAG index."
                )
            if result["results"]:
                with st.expander("Retrieved evidence"):
                    for evidence in result["results"]:
                        st.markdown(f"**Request {evidence.request_id} · {evidence.kind}**")
                        st.write(evidence.content)

    st.session_state.chat_history.append({"role": "assistant", "content": response})
    append_conversation_message("assistant", response, database_path)

st.divider()
st.subheader("Record a resolution")
st.write("Confirm or improve a solution to teach the request-log knowledge base.")
with st.form("resolution_form"):
    request_id_input = st.text_input(
        "Request ID",
        placeholder="Enter an ID, for example 2",
    )
    solution_input = st.text_area(
        "Verified solution",
        placeholder="Enter the verified fix, not the request log details...",
    )
    submitted = st.form_submit_button("Save solution to RAG")
if submitted:
    request_id = request_id_input.strip()
    solution = solution_input.strip()
    if not request_id:
        st.error("Enter a request ID before saving the solution.")
    elif not solution:
        st.error("Enter a verified solution before saving.")
    else:
        try:
            record = get_request(request_id, database_path)
            save_solution(request_id, solution, database_path)
        except (LookupError, ValueError) as error:
            st.error(str(error))
        else:
            LONG_TERM_MEMORY.put(
                f"solution:{request_id}",
                {
                    "request_id": request_id,
                    "status": record["status"] if record else None,
                    "content": solution,
                },
            )
            st.session_state.retriever.refresh()
            st.success(f"Saved the resolution for request {request_id} to RAG.")
