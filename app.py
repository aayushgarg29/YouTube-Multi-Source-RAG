"""
app.py - Streamlit UI
=======================
ChatGPT-style chat interface for the YouTube RAG application.

Run with:
    streamlit run app.py

Features:
- Sidebar: "New Chat", URL input + index button, per-video scope picker, DB stats
- Main: native chat bubbles (st.chat_message) + sticky chat input (st.chat_input)
- New video indexed -> chat automatically scopes to that video + starts a fresh
  conversation, so old videos/chat don't bleed into the new answer. You can
  switch back to "All videos" any time from the sidebar.
"""

import os
import sys

import streamlit as st

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from utils.rag import index_videos, answer_question
from utils.memory import ConversationMemory
from utils.vectordb import get_db_stats, clear_collection, get_indexed_videos
from utils.pdf_export import export_pdf, export_markdown


# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------

st.set_page_config(
    page_title="YouTube RAG",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# CUSTOM CSS - ChatGPT-style look
# ---------------------------------------------------------

st.markdown("""
<style>
    #MainMenu, footer {visibility: hidden;}

    .stApp {
        background-color: #212121;
        color: #ececec;
    }

    [data-testid="stSidebar"] {
        background-color: #171717;
        border-right: 1px solid #2f2f2f;
    }
    [data-testid="stSidebar"] * { color: #ececec; }

    [data-testid="stChatMessage"] {
        background-color: transparent;
        padding: 6px 0;
    }

    .stChatInput textarea {
        background-color: #2f2f2f !important;
        color: #ececec !important;
    }

    .source-box {
        background-color: #171717;
        border: 1px solid #2f2f2f;
        border-radius: 8px;
        padding: 8px 12px;
        margin-top: 6px;
        font-size: 0.85em;
    }
    .source-box a { color: #7ec8ff; text-decoration: none; }

    .video-pill {
        display: inline-block;
        background-color: #2f2f2f;
        border-radius: 14px;
        padding: 3px 10px;
        margin: 2px 4px 2px 0;
        font-size: 0.78em;
        color: #cfcfcf;
    }

    .main-title {
        font-size: 1.4em;
        font-weight: 700;
        color: #ececec;
    }

    .log-box {
        background-color: #0a0a0a;
        border: 1px solid #2f2f2f;
        border-radius: 8px;
        padding: 10px;
        font-family: monospace;
        font-size: 0.78em;
        color: #6fdc8c;
        max-height: 220px;
        overflow-y: auto;
    }

    .stButton > button {
        background-color: #2f2f2f;
        color: #ececec;
        border: 1px solid #4a4a4a;
        border-radius: 8px;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: #3f3f3f;
        border-color: #6fdc8c;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# SESSION STATE INITIALISATION
# ---------------------------------------------------------

def init_session_state():
    """Initialise all Streamlit session state variables."""
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationMemory()
    if "indexing_log" not in st.session_state:
        st.session_state.indexing_log = []
    if "selected_video_ids" not in st.session_state:
        st.session_state.selected_video_ids = []
    if "last_notice" not in st.session_state:
        st.session_state.last_notice = None


init_session_state()

active_video_ids = None  # populated by the sidebar "Chat Scope" section below


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:
    st.markdown("## 🎬 YouTube RAG")
    st.caption("Multi-Source Conversational AI")

    # API Key check
    if not config.GEMINI_API_KEY or config.GEMINI_API_KEY == "your_gemini_api_key_here":
        st.error("GEMINI_API_KEY missing! Add it to your .env file.")
        st.stop()

    # New Chat (ChatGPT-style) - keeps the indexed videos, just clears the conversation
    if st.button("🆕  New Chat", use_container_width=True):
        st.session_state.memory.clear()
        st.session_state.last_notice = None
        st.rerun()

    st.markdown("---")

    # DB Stats
    db_stats = get_db_stats()
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Chunks", db_stats["total_chunks"])
    with col2:
        st.metric("Videos", db_stats["total_videos"])

    st.markdown("---")

    # URL Input
    st.markdown("### 🔗 Add YouTube Videos")
    st.caption("Paste a single URL, playlist URL, or multiple URLs (one per line)")

    url_input = st.text_area(
        label="YouTube URL(s)",
        placeholder=(
            "https://www.youtube.com/watch?v=...\n"
            "https://www.youtube.com/playlist?list=...\n"
            "https://youtu.be/..."
        ),
        height=120,
        label_visibility="collapsed",
    )

    with st.expander("⚙️ Advanced Settings"):
        chunk_size = st.slider("Chunk Size (words)", 100, 1000, config.CHUNK_SIZE, 50)
        chunk_overlap = st.slider("Overlap (words)", 0, 200, config.CHUNK_OVERLAP, 10)
        top_k = st.slider("Results to Retrieve", 1, 20, config.TOP_K_RESULTS, 1)

    if st.button("🚀 Index Videos", use_container_width=True):
        if not url_input.strip():
            st.warning("Please paste at least one YouTube URL.")
        else:
            log_messages = []

            def progress_callback(msg: str):
                log_messages.append(msg)

            with st.spinner("Indexing in progress..."):
                result = index_videos(
                    user_input=url_input.strip(),
                    progress_callback=progress_callback,
                )

            st.session_state.indexing_log = log_messages

            if result["indexed"]:
                # Scope the chat to ONLY the newly indexed video(s) and start
                # a fresh conversation, so the old videos/chat don't bleed in.
                new_ids = [v["video_id"] for v in result["indexed"]]

                for key in list(st.session_state.keys()):
                    if key.startswith("vidcb_"):
                        del st.session_state[key]

                st.session_state.selected_video_ids = new_ids
                st.session_state["chat_scope_radio"] = "Choose videos"
                for vid in new_ids:
                    st.session_state["vidcb_" + vid] = True

                st.session_state.memory.clear()
                st.session_state.last_notice = (
                    "success",
                    "Indexed " + str(len(result["indexed"])) + " new video(s) — "
                    "started a fresh chat scoped to them. "
                    + str(len(result["skipped"])) + " skipped, "
                    + str(len(result["failed"])) + " failed."
                )
            elif result["skipped"]:
                st.session_state.last_notice = (
                    "info",
                    "All " + str(len(result["skipped"])) + " video(s) already indexed."
                )
            else:
                st.session_state.last_notice = (
                    "error",
                    "Indexing failed. Check the log below — "
                    "if it mentions ffmpeg/ffprobe, run: pip install imageio-ffmpeg"
                )

            st.rerun()

    if st.session_state.indexing_log:
        with st.expander("📋 Indexing Log"):
            log_text = "\n".join(st.session_state.indexing_log)
            st.markdown(
                '<div class="log-box">' + log_text.replace("\n", "<br>") + '</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # --- Chat scope: which video(s) am I talking to? ---
    st.markdown("### 🎯 Chat Scope")
    all_videos = get_indexed_videos()

    if not all_videos:
        st.caption("Index a video to start chatting.")
        active_video_ids = None
    else:
        scope = st.radio(
            "Chat scope",
            ["All videos", "Choose videos"],
            key="chat_scope_radio",
            label_visibility="collapsed",
            horizontal=True,
        )

        if scope == "Choose videos":
            selected = []
            for v in all_videos:
                default_checked = v["video_id"] in st.session_state.selected_video_ids
                checked = st.checkbox(
                    v["video_title"][:60],
                    value=default_checked,
                    key="vidcb_" + v["video_id"],
                )
                if checked:
                    selected.append(v["video_id"])
            st.session_state.selected_video_ids = selected
            active_video_ids = selected if selected else None
            if not selected:
                st.caption("No video selected — pick at least one, or switch to \"All videos\".")
        else:
            active_video_ids = None

    st.markdown("---")

    # Export buttons
    st.markdown("### 💾 Export Conversation")
    col_pdf, col_md = st.columns(2)

    with col_pdf:
        if st.button("📄 PDF", use_container_width=True):
            if st.session_state.memory.is_empty():
                st.warning("No conversation to export.")
            else:
                history = st.session_state.memory.get_full_history()
                pdf_path = export_pdf(history)
                with open(pdf_path, "rb") as f:
                    st.download_button(
                        label="Download PDF",
                        data=f.read(),
                        file_name=os.path.basename(pdf_path),
                        mime="application/pdf",
                        use_container_width=True,
                    )

    with col_md:
        if st.button("📝 MD", use_container_width=True):
            if st.session_state.memory.is_empty():
                st.warning("No conversation to export.")
            else:
                history = st.session_state.memory.get_full_history()
                md_path = export_markdown(history)
                with open(md_path, "r", encoding="utf-8") as f:
                    st.download_button(
                        label="Download MD",
                        data=f.read(),
                        file_name=os.path.basename(md_path),
                        mime="text/markdown",
                        use_container_width=True,
                    )

    st.markdown("---")

    if st.button("🗑️ Clear Entire Database", use_container_width=True):
        clear_collection()
        st.session_state.memory.clear()
        st.session_state.selected_video_ids = []
        st.success("Database cleared.")
        st.rerun()


# ---------------------------------------------------------
# MAIN AREA — HEADER
# ---------------------------------------------------------

st.markdown('<div class="main-title">YouTube Multi-Source RAG</div>', unsafe_allow_html=True)

if st.session_state.last_notice:
    level, msg = st.session_state.last_notice
    getattr(st, level)(msg)

db_stats = get_db_stats()
if db_stats["total_chunks"] == 0:
    st.info(
        "No videos indexed yet. Paste YouTube URL(s) in the sidebar "
        "and click **Index Videos** to get started."
    )
else:
    if active_video_ids:
        scoped_titles = [
            v["video_title"] for v in all_videos if v["video_id"] in active_video_ids
        ]
        pills = "".join('<span class="video-pill">🎬 ' + t[:40] + '</span>' for t in scoped_titles)
        st.markdown("Chatting with: " + pills, unsafe_allow_html=True)
    else:
        st.caption(
            "Chatting across all " + str(db_stats["total_videos"]) +
            " indexed video(s) | " + str(db_stats["total_chunks"]) + " chunks"
        )

st.markdown("---")


# ---------------------------------------------------------
# CHAT HISTORY
# ---------------------------------------------------------

for turn in st.session_state.memory.get_full_history():
    with st.chat_message("user"):
        st.markdown(turn["question"])

    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        if turn.get("sources"):
            with st.expander("🔗 Sources"):
                for src in turn["sources"]:
                    st.markdown(
                        "- [" + src.get("video_title", "Unknown") + "](" +
                        src.get("source_url", "#") + ")"
                    )


# ---------------------------------------------------------
# CHAT INPUT (sticky at the bottom, ChatGPT-style)
# ---------------------------------------------------------

user_question = st.chat_input("Ask anything about the indexed videos...")

if user_question:
    if db_stats["total_chunks"] == 0:
        st.error("No videos indexed yet. Please index videos first.")
    else:
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = answer_question(
                    question=user_question,
                    memory=st.session_state.memory,
                    top_k=top_k,
                    video_ids=active_video_ids,
                )
            st.markdown(result["answer"])
            if result.get("sources"):
                with st.expander("🔗 Sources"):
                    for src in result["sources"]:
                        st.markdown(
                            "- [" + src.get("video_title", "Unknown") + "](" +
                            src.get("source_url", "#") + ")"
                        )
