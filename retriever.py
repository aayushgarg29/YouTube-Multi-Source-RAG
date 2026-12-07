"""
retriever.py - Semantic Retrieval Pipeline
============================================
Combines embedding generation and ChromaDB search
into a single clean retrieval interface for the RAG pipeline.
"""

import os
import sys
from typing import List, Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from utils.embedding import embed_query
from utils.vectordb import search_similar_chunks


# ---------------------------------------------------------
# MAIN RETRIEVER
# ---------------------------------------------------------

def retrieve(
    query: str,
    top_k: int = None,
    video_ids: Optional[List[str]] = None,
) -> List[dict]:
    """
    Retrieve the most relevant transcript chunks for a user query.

    Steps:
      1. Embed the query using Gemini Embedding API.
      2. Search ChromaDB for nearest neighbour chunks.
      3. Return ranked results with metadata.

    Args:
        query:     User's question or search string.
        top_k:     Number of results to return (default from config).
        video_ids: Optional list to restrict search to specific videos.

    Returns:
        List of result dicts with: text, video_id, video_title,
        source_url, chunk_number, distance, rank.
        Returns empty list if query embedding fails or no results found.
    """
    top_k = top_k or config.TOP_K_RESULTS

    if not query or not query.strip():
        print("Warning: Empty query passed to retriever.")
        return []

    # Step 1: Embed the query
    query_embedding = embed_query(query.strip())
    if query_embedding is None:
        print("Error: Could not generate embedding for query.")
        return []

    # Step 2: Search ChromaDB
    results = search_similar_chunks(
        query_embedding=query_embedding,
        top_k=top_k,
        video_ids=video_ids,
    )

    if not results:
        print("No relevant chunks found for query.")
        return []

    return results


# ---------------------------------------------------------
# FORMAT CONTEXT FOR LLM
# ---------------------------------------------------------

def format_context(retrieved_chunks: List[dict]) -> str:
    """
    Format retrieved chunks into a clean context string for the LLM prompt.
    Each chunk is labelled with its source video and rank.

    Args:
        retrieved_chunks: List of dicts from retrieve().

    Returns:
        Formatted multi-line string ready to inject into the prompt.
    """
    if not retrieved_chunks:
        return "No relevant context found."

    context_parts = []

    for chunk in retrieved_chunks:
        part = (
            "[Source " + str(chunk["rank"]) + "] "
            "Video: " + chunk["video_title"] + "\n"
            "URL: " + chunk["source_url"] + "\n"
            "Content: " + chunk["text"]
        )
        context_parts.append(part)

    return "\n\n---\n\n".join(context_parts)


def get_unique_sources(retrieved_chunks: List[dict]) -> List[dict]:
    """
    Extract unique source videos from retrieved chunks.
    Used to display source citations in the UI.

    Args:
        retrieved_chunks: List of dicts from retrieve().

    Returns:
        List of unique source dicts with: video_id, video_title, source_url.
    """
    seen = set()
    sources = []

    for chunk in retrieved_chunks:
        vid_id = chunk.get("video_id", "")
        if vid_id and vid_id not in seen:
            seen.add(vid_id)
            sources.append({
                "video_id":    vid_id,
                "video_title": chunk.get("video_title", "Unknown"),
                "source_url":  chunk.get("source_url", ""),
            })

    return sources
