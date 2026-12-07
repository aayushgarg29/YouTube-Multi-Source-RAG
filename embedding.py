"""
embedding.py - Gemini Embedding Generation
============================================
Generates text embeddings using the Gemini Embedding API
(gemini-embedding-001). Includes retry logic and rate-limit
safety delays to stay within free tier limits.
"""

import os
import sys
import time
from typing import List, Optional

import google.generativeai as genai

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Configure Gemini API
genai.configure(api_key=config.GEMINI_API_KEY)


# ---------------------------------------------------------
# SINGLE EMBEDDING
# ---------------------------------------------------------

def embed_text(text: str, task_type: str = "retrieval_document") -> Optional[List[float]]:
    """
    Generate an embedding vector for a single text string.

    Args:
        text:      Input text to embed.
        task_type: Gemini task type hint.
                   Use "retrieval_document" for indexing chunks.
                   Use "retrieval_query" for query embeddings.

    Returns:
        List of floats representing the embedding vector,
        or None if all retries fail.
    """
    if not text or not text.strip():
        print("Warning: Empty text passed to embed_text, skipping.")
        return None

    for attempt in range(1, config.EMBEDDING_MAX_RETRIES + 1):
        try:
            result = genai.embed_content(
                model=config.GEMINI_EMBEDDING_MODEL,
                content=text,
                task_type=task_type,
            )
            return result["embedding"]

        except Exception as e:
            error_msg = str(e)
            print("Embedding attempt " + str(attempt) + " failed: " + error_msg)

            if attempt < config.EMBEDDING_MAX_RETRIES:
                wait = config.EMBEDDING_RETRY_DELAY * attempt
                print("Retrying in " + str(wait) + "s...")
                time.sleep(wait)
            else:
                print("All embedding retries exhausted for text snippet.")
                return None


# ---------------------------------------------------------
# BATCH EMBEDDING WITH RATE LIMIT SAFETY
# ---------------------------------------------------------

def embed_chunks(chunks: List[dict]) -> List[dict]:
    """
    Generate embeddings for a list of text chunks.
    Adds a small delay between calls to respect API rate limits.
    Chunks that fail embedding are skipped with a warning.

    Args:
        chunks: List of chunk dicts (must contain "text" key).

    Returns:
        List of chunk dicts that now include an "embedding" key.
        Chunks with failed embeddings are excluded from output.
    """
    embedded_chunks = []
    total = len(chunks)

    print("Generating embeddings for " + str(total) + " chunks...")

    for i, chunk in enumerate(chunks):
        text = chunk.get("text", "")

        # Progress indicator every 10 chunks
        if (i + 1) % 10 == 0 or (i + 1) == total:
            print("  Progress: " + str(i + 1) + "/" + str(total))

        embedding = embed_text(text, task_type="retrieval_document")

        if embedding is not None:
            chunk_with_embedding = dict(chunk)
            chunk_with_embedding["embedding"] = embedding
            embedded_chunks.append(chunk_with_embedding)
        else:
            print("  Warning: Skipping chunk " + chunk.get("chunk_id", str(i)) + " (embedding failed)")

        # Rate limit safety delay between calls
        time.sleep(config.EMBEDDING_RETRY_DELAY)

    print("Embeddings generated: " + str(len(embedded_chunks)) + "/" + str(total))
    return embedded_chunks


# ---------------------------------------------------------
# QUERY EMBEDDING
# ---------------------------------------------------------

def embed_query(query: str) -> Optional[List[float]]:
    """
    Generate an embedding vector for a user query.
    Uses task_type="retrieval_query" which is optimised
    for semantic search against indexed document embeddings.

    Args:
        query: The user's question or search text.

    Returns:
        Embedding vector as list of floats, or None on failure.
    """
    if not query or not query.strip():
        print("Warning: Empty query passed to embed_query.")
        return None

    return embed_text(query.strip(), task_type="retrieval_query")
