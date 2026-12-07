"""
video_utils.py - YouTube URL Handling
=======================================
Handles all YouTube URL logic:
- Detect input type (single video, playlist, multiple URLs)
- Extract video IDs from any YouTube URL format
- Expand playlist URLs into individual video IDs
- Fetch video metadata (title, channel, duration)
"""

import re
from typing import List
from enum import Enum

import yt_dlp


# ---------------------------------------------------------
# URL TYPE ENUM
# ---------------------------------------------------------

class URLType(Enum):
    """Enum representing the type of YouTube URL input."""
    SINGLE_VIDEO    = "single_video"
    PLAYLIST        = "playlist"
    MULTIPLE_VIDEOS = "multiple_videos"
    INVALID         = "invalid"


# ---------------------------------------------------------
# REGEX PATTERNS
# ---------------------------------------------------------

# Matches all common YouTube video URL formats
VIDEO_ID_PATTERN = re.compile(
    r"(?:v=|youtu\.be/|embed/|shorts/|watch\?v=|v/)([A-Za-z0-9_-]{11})"
)

# Matches YouTube playlist URLs
PLAYLIST_ID_PATTERN = re.compile(r"[?&]list=([A-Za-z0-9_-]+)")


# ---------------------------------------------------------
# URL TYPE DETECTION
# ---------------------------------------------------------

def detect_url_type(user_input: str) -> URLType:
    """
    Detect whether the user input is a single video URL,
    playlist URL, or multiple video URLs.

    Args:
        user_input: Raw string input from the user.

    Returns:
        URLType enum value indicating the input type.
    """
    lines = [line.strip() for line in user_input.strip().splitlines()]
    lines = [line for line in lines if line]

    if not lines:
        return URLType.INVALID

    if len(lines) > 1:
        return URLType.MULTIPLE_VIDEOS

    url = lines[0]

    # Check for comma-separated URLs on one line
    if "," in url:
        parts = [p.strip() for p in url.split(",")]
        valid = [p for p in parts if VIDEO_ID_PATTERN.search(p)]
        if len(valid) > 1:
            return URLType.MULTIPLE_VIDEOS

    if PLAYLIST_ID_PATTERN.search(url):
        return URLType.PLAYLIST

    if VIDEO_ID_PATTERN.search(url):
        return URLType.SINGLE_VIDEO

    return URLType.INVALID


# ---------------------------------------------------------
# VIDEO ID EXTRACTION
# ---------------------------------------------------------

def extract_video_id(url: str) -> str:
    """
    Extract the 11-character YouTube video ID from a URL.

    Args:
        url: A YouTube video URL in any common format.

    Returns:
        The video ID string, or empty string if not found.
    """
    match = VIDEO_ID_PATTERN.search(url)
    return match.group(1) if match else ""


def extract_multiple_video_ids(user_input: str) -> List[str]:
    """
    Extract all video IDs from multi-line or comma-separated input.

    Args:
        user_input: String with multiple YouTube URLs.

    Returns:
        List of unique video ID strings.
    """
    raw = user_input.replace(",", "\n")
    lines = [line.strip() for line in raw.splitlines() if line.strip()]

    video_ids = []
    for line in lines:
        vid_id = extract_video_id(line)
        if vid_id and vid_id not in video_ids:
            video_ids.append(vid_id)

    return video_ids


# ---------------------------------------------------------
# PLAYLIST EXPANSION
# ---------------------------------------------------------

def extract_playlist_video_ids(playlist_url: str) -> List[str]:
    """
    Expand a YouTube playlist URL into a list of video IDs.
    Uses yt-dlp in flat-playlist mode (no downloads).

    Args:
        playlist_url: Full YouTube playlist URL.

    Returns:
        List of video ID strings in playlist order.

    Raises:
        ValueError: If the playlist cannot be fetched or is empty.
    """
    ydl_opts = {
        "quiet": True,
        "extract_flat": True,
        "skip_download": True,
        "no_warnings": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(playlist_url, download=False)

            if not info:
                raise ValueError("Could not fetch playlist info.")

            entries = info.get("entries", [])
            if not entries:
                raise ValueError("Playlist appears to be empty.")

            video_ids = []
            for entry in entries:
                if entry and entry.get("id"):
                    video_ids.append(entry["id"])

            return video_ids

    except yt_dlp.utils.DownloadError as e:
        raise ValueError("Playlist fetch failed: " + str(e))


# ---------------------------------------------------------
# VIDEO METADATA
# ---------------------------------------------------------

def get_video_metadata(video_id: str) -> dict:
    """
    Fetch title and metadata for a YouTube video using yt-dlp.
    No media is downloaded.

    Args:
        video_id: 11-character YouTube video ID.

    Returns:
        Dictionary with: video_id, title, url, duration, channel.
    """
    url = "https://www.youtube.com/watch?v=" + video_id
    ydl_opts = {
        "quiet": True,
        "skip_download": True,
        "no_warnings": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            return {
                "video_id": video_id,
                "title": info.get("title", "Unknown Title"),
                "url": url,
                "duration": info.get("duration", 0),
                "channel": info.get("uploader", "Unknown Channel"),
            }
    except Exception as e:
        print("Warning: Could not fetch metadata for " + video_id + " -> " + str(e))
        return {
            "video_id": video_id,
            "title": "Unknown Title (" + video_id + ")",
            "url": url,
            "duration": 0,
            "channel": "Unknown Channel",
        }


# ---------------------------------------------------------
# MASTER ENTRY POINT
# ---------------------------------------------------------

def process_user_input(user_input: str) -> List[dict]:
    """
    Accept any user input and return a list of video metadata dicts.

    Args:
        user_input: Raw URL string(s) from the user.

    Returns:
        List of dicts with: video_id, title, url, duration, channel.

    Raises:
        ValueError: If input is invalid or no video IDs found.
    """
    url_type = detect_url_type(user_input)
    print("Detected input type: " + url_type.value)

    if url_type == URLType.INVALID:
        raise ValueError(
            "Invalid input. Please provide a valid YouTube video URL, "
            "playlist URL, or multiple video URLs."
        )

    if url_type == URLType.SINGLE_VIDEO:
        video_ids = [extract_video_id(user_input.strip())]

    elif url_type == URLType.PLAYLIST:
        print("Expanding playlist...")
        video_ids = extract_playlist_video_ids(user_input.strip())
        print("Found " + str(len(video_ids)) + " videos in playlist.")

    elif url_type == URLType.MULTIPLE_VIDEOS:
        video_ids = extract_multiple_video_ids(user_input)
        print("Found " + str(len(video_ids)) + " video URLs.")

    if not video_ids:
        raise ValueError("No valid video IDs could be extracted from input.")

    print("Fetching video metadata...")
    videos = []
    for vid_id in video_ids:
        metadata = get_video_metadata(vid_id)
        videos.append(metadata)
        print("  + " + metadata["title"] + " [" + vid_id + "]")

    return videos
