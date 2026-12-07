"""
chunking.py - Smart Text Chunking
===================================
Splits transcript text into overlapping word-based chunks.
Chunk size and overlap are configurable via config.py.
Each chunk carries full metadata for traceability in the vector DB.
"""

import sys
import os
from typing import List

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ---------------------------------------------------------
# CORE CHUNKING FUNCTION
# ---------------------------------------------------------

def chunk_transcript(
    transcript: str,
    video_id: str,
    video_title: str,
    source_url: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[dict]:
    """
    Split a transcript into overlapping word-based chunks with metadata.

    Args:
        transcript:    Full transcript text string.
        video_id:      YouTube video ID for metadata.
        video_title:   Human-readable video title for metadata.
        source_url:    Full YouTube URL for citation in answers.
        chunk_size:    Number of words per chunk (default from config).
        chunk_overlap: Number of overlapping words between chunks (default from config).

    Returns:
        List of chunk dicts, each containing:
            - text:         The chunk text.
            - video_id:     Source video ID.
            - video_title:  Source video title.
            - source_url:   Source video URL.
            - chunk_number: Index of this chunk (0-based).
            - chunk_id:     Unique ID string: video_id_chunkN.
    """
    # Use config defaults if not specified
    chunk_size = chunk_size or config.CHUNK_SIZE
    chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP

    if not transcript or not transcript.strip():
        print("Warning: Empty transcript for video " + video_id)
        return []

    # Tokenize into words (simple whitespace split)
    words = transcript.split()

    if len(words) == 0:
        return []

    chunks = []
    start = 0
    chunk_number = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words).strip()

        if chunk_text:
            chunks.append({
                "text":         chunk_text,
                "video_id":     video_id,
                "video_title":  video_title,
                "source_url":   source_url,
                "chunk_number": chunk_number,
                "chunk_id":     video_id + "_chunk" + str(chunk_number),
            })
            chunk_number += 1

        # Slide window forward (chunk_size - overlap)
        step = chunk_size - chunk_overlap
        if step <= 0:
            step = 1  # Safety guard against bad config
        start += step

    return chunks


# ---------------------------------------------------------
# BATCH CHUNKING (multiple videos)
# ---------------------------------------------------------

def chunk_multiple_videos(videos_data: List[dict]) -> List[dict]:
    """
    Chunk transcripts for multiple videos in one call.

    Args:
        videos_data: List of dicts, each containing:
            - transcript:  Full transcript text.
            - video_id:    Video ID.
            - video_title: Video title.
            - source_url:  Video URL.

    Returns:
        Flat list of all chunks across all videos.
    """
    all_chunks = []

    for video in videos_data:
        video_id    = video.get("video_id", "unknown")
        video_title = video.get("video_title", "Unknown Title")
        source_url  = video.get("source_url", "")
        transcript  = video.get("transcript", "")

        print("Chunking transcript for: " + video_title)
        chunks = chunk_transcript(
            transcript=transcript,
            video_id=video_id,
            video_title=video_title,
            source_url=source_url,
        )
        print("  Created " + str(len(chunks)) + " chunks.")
        all_chunks.extend(chunks)

    print("Total chunks created: " + str(len(all_chunks)))
    return all_chunks


# ---------------------------------------------------------
# UTILITY
# ---------------------------------------------------------

def get_chunk_stats(chunks: List[dict]) -> dict:
    """
    Return basic statistics about a list of chunks.

    Args:
        chunks: List of chunk dicts from chunk_transcript().

    Returns:
        Dict with total_chunks, avg_words, min_words, max_words.
    """
    if not chunks:
        return {
            "total_chunks": 0,
            "avg_words": 0,
            "min_words": 0,
            "max_words": 0,
        }

    word_counts = [len(c["text"].split()) for c in chunks]

    return {
        "total_chunks": len(chunks),
        "avg_words":    round(sum(word_counts) / len(word_counts), 1),
        "min_words":    min(word_counts),
        "max_words":    max(word_counts),
    }
