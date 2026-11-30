"""
app.py - Streamlit Frontend for Multi-PDF Study & Exam Prep Assistant.
Features:
  - Sidebar: Multi-PDF upload, indexing pipeline, knowledge base reset, API key configuration.
  - Tab 1: Ask & Cite (Study Chat) with grounded answers and exact page sources expander.
  - Tab 2: Practice Quiz (MCQ Generator) by Topic or File, persistent radio selections, and instant grading with citations.
"""

import os
import streamlit as st
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from ingest import (
    process_and_index_pdfs,
    clear_vector_store,
    get_indexed_files,
)
from rag_engine import ask_with_citations, generate_mcqs

# Page configuration
st.set_page_config(
    page_title="Multi-PDF Study & Exam Prep Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for polished academic UI
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .citation-badge {
        display: inline-block;
        background-color: #EEF2FF;
        color: #3730A3;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid #C7D2FE;
        margin-right: 0.4rem;
        margin-bottom: 0.3rem;
    }
    .quiz-card {
        background-color: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 1.2rem;
        margin-bottom: 1.2rem;
    }
    .score-banner {
        background: linear-gradient(135deg, #4F46E5 0%, #3B82F6 100%);
        color: white;
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        font-size: 1.25rem;
        font-weight: 600;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

if "quiz_questions" not in st.session_state:
    st.session_state.quiz_questions = None

if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False

if "quiz_user_answers" not in st.session_state:
    st.session_state.quiz_user_answers = {}

# ---------------------------------------------------------
# Sidebar: Setup, PDF Ingestion & Reset
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎓 Assistant Setup")

    # API Key Handling
    env_api_key = os.getenv("GOOGLE_API_KEY", "")
    api_key_input = st.text_input(
        "Google AI Studio API Key",
        value=env_api_key,
        type="password",
        help="Enter your GOOGLE_API_KEY. It can also be set in your .env file.",
    )

    effective_api_key = api_key_input.strip() if api_key_input.strip() else None

    if not effective_api_key:
        st.warning(
            "⚠️ Google API Key missing. Please provide it above or in your `.env` file."
        )

    st.markdown("---")
    st.markdown("### 📚 Study Materials Ingestion")

    uploaded_files = st.file_uploader(
        "Upload lecture notes, textbooks, slides (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or multiple PDF files to index into your personal study knowledge base.",
    )

    col1, col2 = st.columns(2)

    with col1:
        process_btn = st.button("🚀 Process & Index", use_container_width=True)

    with col2:
        clear_btn = st.button("🗑️ Clear All", use_container_width=True)

    # Process and Index PDFs
    if process_btn:
        if not effective_api_key:
            st.error("Please provide a valid Google API Key before indexing.")
        elif not uploaded_files:
            st.warning("Please select at least one PDF file to upload.")
        else:
            with st.spinner("Extracting text page-by-page, chunking, and embedding into ChromaDB..."):
                try:
                    summary = process_and_index_pdfs(
                        uploaded_files=uploaded_files,
                        persist_directory="./chroma_db",
                        api_key=effective_api_key,
                    )
                    st.success(
                        f"Indexed {summary['files_processed']} file(s) across {summary['total_chunks']} chunks!"
                    )

                    if summary["skipped_files"]:
                        with st.expander("⚠️ Skipped / Warning Files"):
                            for s in summary["skipped_files"]:
                                st.write(f"- **{s.get('file')}**: {s.get('reason')}")

                    # Refresh list of indexed files
                    st.session_state.indexed_files = get_indexed_files(
                        persist_directory="./chroma_db", api_key=effective_api_key
                    )
                except Exception as e:
                    st.error(f"Error during indexing: {e}")

    # Clear Knowledge Base
    if clear_btn:
        with st.spinner("Clearing local vector store and resetting session..."):
            res = clear_vector_store("./chroma_db")
            st.session_state.messages = []
            st.session_state.indexed_files = []
            st.session_state.quiz_questions = None
            st.session_state.quiz_submitted = False
            st.session_state.quiz_user_answers = {}
            if res.get("status") == "success":
                st.success("Knowledge base cleared successfully!")
            else:
                st.warning(f"Note: {res.get('message')}")
            st.rerun()

    # Automatically refresh indexed files list if empty but db exists
    if not st.session_state.indexed_files and effective_api_key:
        try:
            st.session_state.indexed_files = get_indexed_files(
                persist_directory="./chroma_db", api_key=effective_api_key
            )
        except Exception:
            pass

    st.markdown("---")
    st.markdown("### 📑 Indexed Documents")
    if st.session_state.indexed_files:
        for f in st.session_state.indexed_files:
            st.markdown(f"- 📄 `{f}`")
    else:
        st.info("No documents currently indexed. Upload your PDFs above.")

# ---------------------------------------------------------
# Main UI Tabs
# ---------------------------------------------------------
st.markdown(
    '<div class="main-header">Multi-PDF Study & Exam Prep Assistant</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">Interactive academic tutor with strict page-level citations and custom practice quizzes.</div>',
    unsafe_allow_html=True,
)

tab_chat, tab_quiz = st.tabs(["📖 Ask & Cite (Study Chat)", "📝 Practice Quiz (MCQ Generator)"])

# =========================================================
# TAB 1: Ask & Cite (Study Chat)
# =========================================================
with tab_chat:
    st.markdown("#### Ask Questions from Your Uploaded Notes")
    st.caption("Answers are strictly verified against your indexed PDFs with exact page-level citations.")

    # Render persistent conversation
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            sources = msg.get("sources", [])
            if sources:
                with st.expander(f"📌 View Exact Page Sources & Excerpts ({len(sources)} cited)"):
                    for idx, src in enumerate(sources, 1):
                        st.markdown(
                            f"**Source {idx}:** <span class='citation-badge'>📄 {src['file']}</span> "
                            f"<span class='citation-badge'>Page {src['page']}</span>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(f"> *\"{src['snippet']}\"*")
                        st.divider()

    # Chat user input
    user_query = st.chat_input("Ask a question about your study materials...")

    if user_query:
        if not effective_api_key:
            st.error("Please configure your Google API Key in the sidebar or `.env` file.")
        elif not st.session_state.indexed_files:
            st.warning("Please upload and index at least one PDF in the sidebar before asking questions.")
        else:
            # Display user message
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            # Generate grounded response
            with st.chat_message("assistant"):
                with st.spinner("Searching documents & generating grounded response with citations..."):
                    result = ask_with_citations(
                        question=user_query,
                        k=5,
                        persist_directory="./chroma_db",
                        api_key=effective_api_key,
                    )
                    answer = result.get("answer", "")
                    sources = result.get("sources", [])

                    st.markdown(answer)

                    if sources:
                        with st.expander(f"📌 View Exact Page Sources & Excerpts ({len(sources)} cited)"):
                            for idx, src in enumerate(sources, 1):
                                st.markdown(
                                    f"**Source {idx}:** <span class='citation-badge'>📄 {src['file']}</span> "
                                    f"<span class='citation-badge'>Page {src['page']}</span>",
                                    unsafe_allow_html=True,
                                )
                                st.markdown(f"> *\"{src['snippet']}\"*")
                                st.divider()

                    # Save to state
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })

# =========================================================
# TAB 2: Practice Quiz (MCQ Generator)
# =========================================================
with tab_quiz:
    st.markdown("#### Multiple-Choice Practice Quiz Generator")
    st.caption("Generate custom exam questions testing your knowledge from a specific document or broad topic.")

    # Quiz Configuration Controls
    col_mode, col_count = st.columns([3, 1])

    with col_mode:
        quiz_mode = st.radio(
            "Generate Quiz Questions From:",
            ["Specific Uploaded File", "Custom Topic"],
            horizontal=True,
        )

    with col_count:
        num_questions = st.selectbox("Number of Questions:", [5, 10], index=0)

    target_param = ""
    if quiz_mode == "Specific Uploaded File":
        if st.session_state.indexed_files:
            target_param = st.selectbox(
                "Select Document to Test:",
                st.session_state.indexed_files,
                help="Questions will be strictly pulled from this specific PDF.",
            )
        else:
            st.info("No documents indexed yet. Upload a PDF in the sidebar first.")
    else:
        target_param = st.text_input(
            "Enter Topic / Concept / Chapter name:",
            placeholder="e.g., Photosynthesis light reactions, Database normalization, Operating system deadlocks",
            help="The engine retrieves the most relevant concepts across all your uploaded notes.",
        )

    generate_btn = st.button("✨ Generate Practice Quiz", type="primary")

    if generate_btn:
        if not effective_api_key:
            st.error("Please configure your Google API Key in the sidebar or `.env` file.")
        elif not st.session_state.indexed_files:
            st.warning("Please upload and index your PDFs in the sidebar first.")
        elif not target_param or not str(target_param).strip():
            st.warning("Please select a file or enter a topic.")
        else:
            with st.spinner(f"Generating {num_questions} exam-standard MCQs with strict citations..."):
                try:
                    mode_flag = "file" if quiz_mode == "Specific Uploaded File" else "topic"
                    questions = generate_mcqs(
                        target=target_param.strip(),
                        mode=mode_flag,
                        num_questions=int(num_questions),
                        persist_directory="./chroma_db",
                        api_key=effective_api_key,
                    )
                    # Reset quiz session state
                    st.session_state.quiz_questions = questions
                    st.session_state.quiz_submitted = False
                    st.session_state.quiz_user_answers = {}
                    st.rerun()
                except Exception as err:
                    st.error(f"Quiz generation error: {err}")

    # Render Generated Quiz
    if st.session_state.quiz_questions:
        st.markdown("---")
        questions = st.session_state.quiz_questions
        total_q = len(questions)

        # Render Score Banner if submitted
        if st.session_state.quiz_submitted:
            correct_count = 0
            for idx, q in enumerate(questions):
                selected = st.session_state.quiz_user_answers.get(idx)
                if selected == q["correct_answer"]:
                    correct_count += 1

            pct = int((correct_count / total_q) * 100) if total_q > 0 else 0
            st.markdown(
                f'<div class="score-banner">'
                f'🏆 Exam Score: {correct_count} / {total_q} ({pct}%)'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Render questions
        for idx, q in enumerate(questions):
            st.markdown(f"### Question {idx + 1}")
            st.markdown(f"**{q['question']}**")

            options_dict = q["options"]  # e.g. {"A": "text", "B": "text", ...}
            option_keys = ["A", "B", "C", "D"]
            formatted_options = [
                f"{k}) {options_dict.get(k, '')}" for k in option_keys if k in options_dict
            ]

            # Current selection
            current_choice = st.session_state.quiz_user_answers.get(idx, None)
            default_index = 0
            if current_choice and current_choice in option_keys:
                default_index = option_keys.index(current_choice)

            # Radio option for question
            radio_key = f"quiz_radio_{idx}"
            selected_option_str = st.radio(
                f"Choose your answer for Question {idx + 1}:",
                options=formatted_options,
                index=default_index if not st.session_state.quiz_submitted else default_index,
                key=radio_key,
                disabled=st.session_state.quiz_submitted,
                label_visibility="collapsed",
            )

            # Store user choice in state
            if selected_option_str:
                selected_letter = selected_option_str[0]  # Extracts 'A', 'B', 'C', or 'D'
                st.session_state.quiz_user_answers[idx] = selected_letter

            # If quiz is submitted, reveal answer, explanation and citation
            if st.session_state.quiz_submitted:
                user_ans = st.session_state.quiz_user_answers.get(idx)
                correct_ans = q["correct_answer"]
                citation = q.get("citation", "Uploaded notes")
                explanation = q.get("explanation", "")

                if user_ans == correct_ans:
                    st.success(f"✅ **Correct!** You selected ({user_ans}).")
                else:
                    st.error(
                        f"❌ **Incorrect.** You selected ({user_ans}), but the correct answer is **({correct_ans})**."
                    )

                st.markdown(
                    f"**💡 Explanation:** {explanation}\n\n"
                    f"**📖 Source Citation:** <span class='citation-badge'>📍 {citation}</span>",
                    unsafe_allow_html=True,
                )

            st.divider()

        # Submit / Retake Controls
        col_sub, col_reset = st.columns([1, 1])

        with col_sub:
            if not st.session_state.quiz_submitted:
                if st.button("🎯 Submit & Grade Quiz", type="primary", use_container_width=True):
                    st.session_state.quiz_submitted = True
                    st.rerun()

        with col_reset:
            if st.session_state.quiz_submitted:
                if st.button("🔄 Retake or Generate New Quiz", use_container_width=True):
                    st.session_state.quiz_submitted = False
                    st.session_state.quiz_user_answers = {}
                    st.rerun()
