"""
vectordb.py - ChromaDB Vector Store
=====================================
Manages the persistent ChromaDB collection.
Handles storing, deduplication, and retrieval of embedded chunks.
Always uses PersistentClient — never in-memory ChromaDB.
"""

import os
import sys
from typing import List, Optional

import chromadb
from chromadb.config import Settings

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ---------------------------------------------------------
# CLIENT + COLLECTION INITIALISATION
# ---------------------------------------------------------

def get_chroma_client() -> chromadb.PersistentClient:
    """
    Create or connect to the persistent ChromaDB client.

    Returns:
        chromadb.PersistentClient instance pointing to chroma_db/.
    """
    os.makedirs(config.CHROMA_DB_PATH, exist_ok=True)
    client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
    return client


def get_collection() -> chromadb.Collection:
    """
    Get or create the main ChromaDB collection.
    Uses cosine similarity for semantic search.

    Returns:
        ChromaDB Collection object.
    """
    client = get_chroma_client()
    collection = client.get_or_create_collection(
        name=config.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


# ---------------------------------------------------------
# DEDUPLICATION
# ---------------------------------------------------------

def is_video_indexed(video_id: str) -> bool:
    """
    Check if a video has already been indexed in ChromaDB.
    Avoids re-processing videos that are already stored.

    Args:
        video_id: YouTube video ID.

    Returns:
        True if the video has at least one chunk in the DB.
    """
    try:
        collection = get_collection()
        results = collection.get(
            where={"video_id": video_id},
            limit=1,
        )
        return len(results["ids"]) > 0
    except Exception as e:
        print("Deduplication check failed for " + video_id + ": " + str(e))
        return False


# ---------------------------------------------------------
# STORE CHUNKS
# ---------------------------------------------------------

def store_chunks(embedded_chunks: List[dict]) -> int:
    """
    Store embedded chunks in the persistent ChromaDB collection.
    Each chunk is stored with its embedding vector and metadata.

    Args:
        embedded_chunks: List of chunk dicts with "embedding" key included.

    Returns:
        Number of chunks successfully stored.
    """
    if not embedded_chunks:
        print("No chunks to store.")
        return 0

    collection = get_collection()

    ids         = []
    embeddings  = []
    documents   = []
    metadatas   = []

    for chunk in embedded_chunks:
        chunk_id = chunk.get("chunk_id", "")
        if not chunk_id or not chunk.get("embedding"):
            continue

        ids.append(chunk_id)
        embeddings.append(chunk["embedding"])
        documents.append(chunk["text"])
        metadatas.append({
            "video_id":     chunk.get("video_id", ""),
            "video_title":  chunk.get("video_title", ""),
            "source_url":   chunk.get("source_url", ""),
            "chunk_number": chunk.get("chunk_number", 0),
        })

    if not ids:
        print("No valid chunks to store after filtering.")
        return 0

    # ChromaDB upsert handles duplicates gracefully
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    print("Stored " + str(len(ids)) + " chunks in ChromaDB.")
    return len(ids)


# ---------------------------------------------------------
# SEMANTIC SEARCH
# ---------------------------------------------------------

def search_similar_chunks(
    query_embedding: List[float],
    top_k: int = None,
    video_ids: Optional[List[str]] = None,
) -> List[dict]:
    """
    Retrieve the most semantically similar chunks for a query embedding.

    Args:
        query_embedding: Embedding vector for the user query.
        top_k:           Number of results to return (default from config).
        video_ids:       Optional filter — only search within these video IDs.

    Returns:
        List of result dicts with: text, metadata, distance, rank.
    """
    top_k = top_k or config.TOP_K_RESULTS

    collection = get_collection()

    query_params = {
        "query_embeddings": [query_embedding],
        "n_results": top_k,
        "include": ["documents", "metadatas", "distances"],
    }

    # Optional: filter by specific video IDs
    if video_ids and len(video_ids) == 1:
        query_params["where"] = {"video_id": video_ids[0]}
    elif video_ids and len(video_ids) > 1:
        query_params["where"] = {"video_id": {"$in": video_ids}}

    try:
        results = collection.query(**query_params)
    except Exception as e:
        print("ChromaDB query failed: " + str(e))
        return []

    # Format results
    formatted = []
    documents  = results.get("documents", [[]])[0]
    metadatas  = results.get("metadatas", [[]])[0]
    distances  = results.get("distances", [[]])[0]

    for i, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances)):
        formatted.append({
            "text":        doc,
            "video_id":    meta.get("video_id", ""),
            "video_title": meta.get("video_title", ""),
            "source_url":  meta.get("source_url", ""),
            "chunk_number": meta.get("chunk_number", 0),
            "distance":    dist,
            "rank":        i + 1,
        })

    return formatted


# ---------------------------------------------------------
# DB STATS
# ---------------------------------------------------------

def get_db_stats() -> dict:
    """
    Return basic statistics about the current ChromaDB collection.

    Returns:
        Dict with total_chunks and indexed_video_ids list.
    """
    try:
        collection = get_collection()
        total = collection.count()

        # Get all unique video IDs
        all_meta = collection.get(include=["metadatas"])
        video_ids = list({
            m.get("video_id", "")
            for m in all_meta.get("metadatas", [])
            if m.get("video_id")
        })

        return {
            "total_chunks":      total,
            "indexed_video_ids": video_ids,
            "total_videos":      len(video_ids),
        }
    except Exception as e:
        print("Could not fetch DB stats: " + str(e))
        return {
            "total_chunks":      0,
            "indexed_video_ids": [],
            "total_videos":      0,
        }


def get_indexed_videos() -> List[dict]:
    """
    Return metadata for every distinct video currently stored in ChromaDB.

    Returns:
        List of dicts: {video_id, video_title, source_url, chunk_count},
        ordered by first-seen order in the collection.
    """
    try:
        collection = get_collection()
        all_data = collection.get(include=["metadatas"])
        metadatas = all_data.get("metadatas", [])

        videos = {}
        for m in metadatas:
            vid = m.get("video_id", "")
            if not vid:
                continue
            if vid not in videos:
                videos[vid] = {
                    "video_id": vid,
                    "video_title": m.get("video_title", "Unknown"),
                    "source_url": m.get("source_url", ""),
                    "chunk_count": 0,
                }
            videos[vid]["chunk_count"] += 1

        return list(videos.values())
    except Exception as e:
        print("Could not fetch indexed videos: " + str(e))
        return []


def clear_collection() -> None:
    """
    Delete and recreate the ChromaDB collection.
    Use with caution — this removes all indexed data.
    """
    client = get_chroma_client()
    try:
        client.delete_collection(name=config.CHROMA_COLLECTION_NAME)
        print("Collection cleared.")
    except Exception:
        pass
    client.get_or_create_collection(
        name=config.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    print("Fresh collection created.")
