"""
rag.py - RAG Pipeline (Retrieval Augmented Generation)
========================================================
Combines retrieval + conversation memory + Gemini LLM
to produce grounded, cited answers from indexed transcripts.
Never hallucinates — answers only from retrieved context.
"""

import os
import sys
from typing import List, Optional

import google.generativeai as genai

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from utils.retriever import retrieve, format_context, get_unique_sources
from utils.memory import ConversationMemory

# Configure Gemini
genai.configure(api_key=config.GEMINI_API_KEY)


# ---------------------------------------------------------
# PROMPT BUILDER
# ---------------------------------------------------------

def build_prompt(
    question: str,
    context: str,
    conversation_history: str = "",
) -> str:
    """
    Build the full prompt for the Gemini LLM.
    Instructs the model to answer ONLY from provided context.

    Args:
        question:             User's current question.
        context:              Formatted retrieved transcript chunks.
        conversation_history: Formatted string of previous turns.

    Returns:
        Complete prompt string ready to send to Gemini.
    """
    history_section = ""
    if conversation_history:
        history_section = """
CONVERSATION HISTORY:
{history}

""".format(history=conversation_history)

    prompt = """You are an AI assistant that answers questions strictly based on YouTube video transcripts.

RULES:
1. Answer ONLY using the provided transcript context below.
2. If the answer is not found in the context, respond exactly with:
   "I couldn't find this information in the indexed videos."
3. Never hallucinate or use outside knowledge.
4. Always structure your answer with:
   - A detailed explanation
   - Key points (as a bullet list)
   - Source video references

{history_section}TRANSCRIPT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:""".format(
        history_section=history_section,
        context=context,
        question=question,
    )

    return prompt


# ---------------------------------------------------------
# GEMINI LLM CALL
# ---------------------------------------------------------

def call_gemini(prompt: str) -> str:
    """
    Send a prompt to Gemini 2.5 Flash and return the response text.

    Args:
        prompt: Full prompt string.

    Returns:
        Model response text, or error message string on failure.
    """
    try:
        model = genai.GenerativeModel(model_name=config.GEMINI_LLM_MODEL)
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        error = str(e)
        print("Gemini LLM call failed: " + error)
        return "I encountered an error while generating the response. Please try again. Error: " + error


# ---------------------------------------------------------
# MAIN RAG FUNCTION
# ---------------------------------------------------------

def answer_question(
    question: str,
    memory: ConversationMemory,
    top_k: int = None,
    video_ids: Optional[List[str]] = None,
) -> dict:
    """
    Full RAG pipeline: retrieve -> build prompt -> generate answer.

    Args:
        question:  User's question string.
        memory:    ConversationMemory instance for multi-turn context.
        top_k:     Number of chunks to retrieve (default from config).
        video_ids: Optional list to restrict search to specific videos.

    Returns:
        Dict with:
            - answer:   Generated answer string.
            - sources:  List of unique source dicts cited.
            - chunks:   Raw retrieved chunks (for debugging).
            - question: Original question (echoed back).
    """
    top_k = top_k or config.TOP_K_RESULTS

    # Validate question
    if not question or not question.strip():
        return {
            "answer":   "Please enter a valid question.",
            "sources":  [],
            "chunks":   [],
            "question": question,
        }

    print("Processing question: " + question[:80] + "...")

    # Step 1: Retrieve relevant chunks
    retrieved_chunks = retrieve(
        query=question,
        top_k=top_k,
        video_ids=video_ids,
    )

    if not retrieved_chunks:
        no_info = "I couldn't find this information in the indexed videos."
        memory.add_turn(question=question, answer=no_info, sources=[])
        return {
            "answer":   no_info,
            "sources":  [],
            "chunks":   [],
            "question": question,
        }

    # Step 2: Format context for prompt
    context = format_context(retrieved_chunks)

    # Step 3: Get conversation history
    conversation_history = memory.format_history_for_prompt()

    # Step 4: Build prompt
    prompt = build_prompt(
        question=question,
        context=context,
        conversation_history=conversation_history,
    )

    # Step 5: Generate answer via Gemini
    answer = call_gemini(prompt)

    # Step 6: Extract unique sources for citation
    sources = get_unique_sources(retrieved_chunks)

    # Step 7: Save to memory
    memory.add_turn(
        question=question,
        answer=answer,
        sources=sources,
    )

    print("Answer generated. Sources: " + str(len(sources)))

    return {
        "answer":   answer,
        "sources":  sources,
        "chunks":   retrieved_chunks,
        "question": question,
    }


# ---------------------------------------------------------
# INDEXING PIPELINE
# ---------------------------------------------------------

def index_videos(user_input: str, progress_callback=None) -> dict:
    """
    Full indexing pipeline for any YouTube URL input.
    Handles single video, playlist, or multiple URLs.
    Skips already-indexed videos automatically.

    Args:
        user_input:        Raw URL string from the user.
        progress_callback: Optional callable(message: str) for UI updates.

    Returns:
        Dict with:
            - indexed:  List of successfully indexed video metadata dicts.
            - skipped:  List of video IDs skipped (already indexed).
            - failed:   List of video IDs that failed.
            - total:    Total videos processed.
    """
    from utils.video_utils import process_user_input
    from utils.transcript_utils import get_transcript
    from utils.chunking import chunk_transcript
    from utils.embedding import embed_chunks
    from utils.vectordb import store_chunks, is_video_indexed

    def log(msg: str):
        print(msg)
        if progress_callback:
            progress_callback(msg)

    indexed = []
    skipped = []
    failed  = []

    # Step 1: Detect and expand URLs
    log("Step 1/5: Detecting URL type and expanding...")
    try:
        videos = process_user_input(user_input)
    except ValueError as e:
        log("URL processing failed: " + str(e))
        return {"indexed": [], "skipped": [], "failed": [], "total": 0}

    log("Found " + str(len(videos)) + " video(s) to process.")

    for video in videos:
        video_id    = video["video_id"]
        video_title = video["title"]
        source_url  = video["url"]

        log("\nProcessing: " + video_title + " [" + video_id + "]")

        # Step 2: Deduplication check
        if is_video_indexed(video_id):
            log("  Already indexed — skipping.")
            skipped.append(video_id)
            continue

        try:
            # Step 3: Fetch transcript
            log("  Step 2/5: Fetching transcript...")
            transcript = get_transcript(video_id)

            # Step 4: Chunk transcript
            log("  Step 3/5: Chunking transcript...")
            chunks = chunk_transcript(
                transcript=transcript,
                video_id=video_id,
                video_title=video_title,
                source_url=source_url,
            )
            log("  Created " + str(len(chunks)) + " chunks.")

            if not chunks:
                log("  Warning: No chunks generated — skipping.")
                failed.append(video_id)
                continue

            # Step 5: Generate embeddings
            log("  Step 4/5: Generating embeddings...")
            embedded_chunks = embed_chunks(chunks)

            if not embedded_chunks:
                log("  Warning: No embeddings generated — skipping.")
                failed.append(video_id)
                continue

            # Step 6: Store in ChromaDB
            log("  Step 5/5: Storing in ChromaDB...")
            count = store_chunks(embedded_chunks)
            log("  Stored " + str(count) + " chunks successfully.")

            indexed.append(video)

        except Exception as e:
            log("  Failed to index " + video_id + ": " + str(e))
            failed.append(video_id)

    log("\nIndexing complete.")
    log("  Indexed: " + str(len(indexed)))
    log("  Skipped: " + str(len(skipped)))
    log("  Failed:  " + str(len(failed)))

    return {
        "indexed": indexed,
        "skipped": skipped,
        "failed":  failed,
        "total":   len(videos),
    }
