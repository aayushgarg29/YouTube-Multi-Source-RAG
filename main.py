"""
main.py - Terminal Runner
==========================
Run the YouTube RAG pipeline from the command line.
Useful for testing without launching the Streamlit UI.

Usage:
    python main.py
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from utils.rag import index_videos, answer_question
from utils.memory import ConversationMemory
from utils.vectordb import get_db_stats
from utils.pdf_export import export_pdf, export_markdown


def print_banner():
    """Print the application banner."""
    print("=" * 60)
    print("  YouTube Multi-Source Conversational RAG")
    print("  Powered by Gemini 2.5 Flash + ChromaDB")
    print("=" * 60)


def print_sources(sources: list):
    """Print source citations in a readable format."""
    if not sources:
        return
    print("\nSources:")
    for src in sources:
        print("  - " + src.get("video_title", "Unknown"))
        print("    " + src.get("source_url", ""))


def main():
    """Main interactive loop for terminal usage."""
    print_banner()

    # Validate API key
    if not config.GEMINI_API_KEY or config.GEMINI_API_KEY == "your_gemini_api_key_here":
        print("\nERROR: Please set your GEMINI_API_KEY in the .env file.")
        print("Get a free key at: https://aistudio.google.com/app/apikey")
        sys.exit(1)

    # Show current DB stats
    stats = get_db_stats()
    print("\nCurrent index stats:")
    print("  Total chunks:  " + str(stats["total_chunks"]))
    print("  Total videos:  " + str(stats["total_videos"]))

    memory = ConversationMemory()

    # --- INDEXING ---
    print("\n" + "-" * 60)
    print("STEP 1: Index YouTube Videos")
    print("-" * 60)
    print("Enter YouTube URL(s). Options:")
    print("  - Single video URL")
    print("  - Playlist URL")
    print("  - Multiple URLs (one per line, blank line to finish)")
    print("  - Press Enter to skip indexing (use existing index)")
    print("")

    url_lines = []
    while True:
        line = input("URL: ").strip()
        if not line:
            break
        url_lines.append(line)

    if url_lines:
        user_input = "\n".join(url_lines)
        print("\nStarting indexing pipeline...")
        result = index_videos(user_input)
        print("\nIndexing summary:")
        print("  Indexed: " + str(len(result["indexed"])))
        print("  Skipped: " + str(len(result["skipped"])))
        print("  Failed:  " + str(len(result["failed"])))
    else:
        print("Skipping indexing — using existing ChromaDB index.")

    # Check if index has content
    stats = get_db_stats()
    if stats["total_chunks"] == 0:
        print("\nNo videos indexed yet. Please index at least one video first.")
        sys.exit(0)

    print("\n" + str(stats["total_chunks"]) + " chunks ready across "
          + str(stats["total_videos"]) + " video(s).")

    # --- Q&A LOOP ---
    print("\n" + "-" * 60)
    print("STEP 2: Ask Questions")
    print("-" * 60)
    print("Commands:")
    print("  'quit'     - Exit the application")
    print("  'clear'    - Clear conversation memory")
    print("  'export'   - Export conversation to PDF + Markdown")
    print("  'stats'    - Show DB stats")
    print("")

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting...")
            break

        if not question:
            continue

        if question.lower() == "quit":
            print("Goodbye!")
            break

        if question.lower() == "clear":
            memory.clear()
            print("Conversation memory cleared.")
            continue

        if question.lower() == "stats":
            s = get_db_stats()
            print("Chunks: " + str(s["total_chunks"]) +
                  " | Videos: " + str(s["total_videos"]))
            m = memory.get_stats()
            print("Turns:  " + str(m["total_turns"]) +
                  " | Sources cited: " + str(m["unique_sources"]))
            continue

        if question.lower() == "export":
            if memory.is_empty():
                print("No conversation to export yet.")
                continue
            history = memory.get_full_history()
            pdf_path = export_pdf(history)
            md_path  = export_markdown(history)
            print("Exported PDF:      " + pdf_path)
            print("Exported Markdown: " + md_path)
            continue

        # Generate answer
        print("\nSearching and generating answer...")
        result = answer_question(question=question, memory=memory)

        print("\nAI: " + result["answer"])
        print_sources(result["sources"])


if __name__ == "__main__":
    main()
