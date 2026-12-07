"""
transcript_utils.py - Transcript Fetching
==========================================
Fetches transcripts for YouTube videos.
Primary:  YouTube Transcript API
Fallback: Download audio with yt-dlp -> Transcribe with Faster-Whisper
Caches transcripts as JSON to avoid redundant API calls.
"""

import os
import json
import sys
from typing import Optional

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ---------------------------------------------------------
# TRANSCRIPT CACHE HELPERS
# ---------------------------------------------------------

def _get_cache_path(video_id: str) -> str:
    """Return the JSON cache file path for a given video ID."""
    return os.path.join(config.TRANSCRIPTS_PATH, video_id + ".json")


def _load_cached_transcript(video_id: str) -> Optional[str]:
    """
    Load transcript from local cache if it exists.

    Args:
        video_id: YouTube video ID.

    Returns:
        Transcript text string, or None if not cached.
    """
    cache_path = _get_cache_path(video_id)
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("transcript", None)
    return None


def _save_transcript_cache(video_id: str, transcript: str) -> None:
    """
    Save transcript text to local JSON cache.

    Args:
        video_id: YouTube video ID.
        transcript: Full transcript text.
    """
    os.makedirs(config.TRANSCRIPTS_PATH, exist_ok=True)
    cache_path = _get_cache_path(video_id)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump({"video_id": video_id, "transcript": transcript}, f, ensure_ascii=False)


# ---------------------------------------------------------
# PRIMARY: YOUTUBE TRANSCRIPT API
# ---------------------------------------------------------

def fetch_transcript_via_api(video_id: str) -> Optional[str]:
    """
    Fetch transcript using YouTube Transcript API.
    Tries English first, then falls back to any available language.

    Args:
        video_id: YouTube video ID.

    Returns:
        Full transcript as a single string, or None if unavailable.
    """
    try:
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)

        # Try manually created English transcript first
        try:
            transcript = transcript_list.find_manually_created_transcript(["en"])
        except Exception:
            # Fall back to auto-generated or any available language
            try:
                transcript = transcript_list.find_generated_transcript(["en"])
            except Exception:
                # Use whatever is available
                transcript = next(iter(transcript_list))

        segments = transcript.fetch()
        full_text = " ".join([seg.text for seg in segments])
        return full_text.strip()

    except (TranscriptsDisabled, NoTranscriptFound):
        return None
    except Exception as e:
        print("Transcript API error for " + video_id + ": " + str(e))
        return None


# ---------------------------------------------------------
# FALLBACK: yt-dlp + Faster-Whisper
# ---------------------------------------------------------

def _get_ffmpeg_location() -> Optional[str]:
    """
    Resolve a working ffmpeg binary without requiring a system install.

    Order of attempts:
      1. FFMPEG_LOCATION env var / config override, if set.
      2. A system ffmpeg already on PATH.
      3. The static binary bundled by the `imageio-ffmpeg` pip package
         (auto-downloaded on first use, no admin rights / installer needed).

    Returns:
        Path to an ffmpeg executable (or its containing folder), or None
        if no ffmpeg could be found/provisioned.
    """
    import shutil

    env_path = os.getenv("FFMPEG_LOCATION") or getattr(config, "FFMPEG_LOCATION", None)
    if env_path and os.path.exists(env_path):
        return env_path

    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        print("  Could not auto-provision ffmpeg via imageio-ffmpeg: " + str(e))
        return None


def download_audio(video_id: str) -> Optional[str]:
    """
    Download audio from a YouTube video using yt-dlp.

    Args:
        video_id: YouTube video ID.

    Returns:
        Path to downloaded audio file, or None if download failed.
    """
    import yt_dlp

    os.makedirs(config.DOWNLOADS_PATH, exist_ok=True)
    output_path = os.path.join(config.DOWNLOADS_PATH, video_id)
    audio_file = output_path + ".mp3"

    # Skip download if already exists
    if os.path.exists(audio_file):
        print("  Audio already downloaded: " + audio_file)
        return audio_file

    ffmpeg_location = _get_ffmpeg_location()
    if not ffmpeg_location:
        print(
            "  ffmpeg not found and could not be auto-provisioned. "
            "Install the 'imageio-ffmpeg' package (pip install imageio-ffmpeg) "
            "or install ffmpeg system-wide and make sure it's on PATH."
        )
        return None

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "quiet": True,
        "no_warnings": True,
        "ffmpeg_location": ffmpeg_location,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "128",
        }],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            url = "https://www.youtube.com/watch?v=" + video_id
            ydl.download([url])
        print("  Audio downloaded: " + audio_file)
        return audio_file
    except Exception as e:
        print("  Audio download failed for " + video_id + ": " + str(e))
        return None


def transcribe_audio_with_whisper(audio_path: str) -> Optional[str]:
    """
    Transcribe an audio file using Faster-Whisper.

    Args:
        audio_path: Path to the local audio file.

    Returns:
        Transcribed text as a string, or None if transcription failed.
    """
    try:
        from faster_whisper import WhisperModel

        print("  Loading Faster-Whisper model (" + config.WHISPER_MODEL_SIZE + ")...")
        model = WhisperModel(
            config.WHISPER_MODEL_SIZE,
            device="cpu",
            compute_type="int8"
        )

        print("  Transcribing audio... (this may take a few minutes)")
        segments, info = model.transcribe(audio_path, beam_size=5)

        full_text = " ".join([segment.text.strip() for segment in segments])
        print("  Transcription complete. Language detected: " + info.language)
        return full_text.strip()

    except Exception as e:
        print("  Whisper transcription failed: " + str(e))
        return None


def fetch_transcript_via_whisper(video_id: str) -> Optional[str]:
    """
    Full fallback pipeline: download audio then transcribe with Whisper.

    Args:
        video_id: YouTube video ID.

    Returns:
        Transcript text or None if the entire fallback fails.
    """
    print("  Falling back to Faster-Whisper for video: " + video_id)

    audio_path = download_audio(video_id)
    if not audio_path:
        return None

    transcript = transcribe_audio_with_whisper(audio_path)

    # Clean up downloaded audio to save disk space
    if audio_path and os.path.exists(audio_path):
        try:
            os.remove(audio_path)
        except Exception:
            pass

    return transcript


# ---------------------------------------------------------
# MAIN TRANSCRIPT FETCHER
# ---------------------------------------------------------

def get_transcript(video_id: str) -> str:
    """
    Master function to get transcript for a video.
    Order of attempts:
      1. Local cache
      2. YouTube Transcript API
      3. Faster-Whisper fallback

    Args:
        video_id: YouTube video ID.

    Returns:
        Full transcript text string.

    Raises:
        RuntimeError: If all methods fail to retrieve a transcript.
    """
    print("Fetching transcript for video: " + video_id)

    # 1. Check cache
    cached = _load_cached_transcript(video_id)
    if cached:
        print("  Loaded from cache.")
        return cached

    # 2. Try YouTube Transcript API
    print("  Trying YouTube Transcript API...")
    transcript = fetch_transcript_via_api(video_id)
    if transcript:
        print("  Transcript fetched via YouTube API.")
        _save_transcript_cache(video_id, transcript)
        return transcript

    # 3. Fallback to Whisper
    print("  YouTube Transcript API unavailable. Trying Faster-Whisper...")
    transcript = fetch_transcript_via_whisper(video_id)
    if transcript:
        print("  Transcript generated via Faster-Whisper.")
        _save_transcript_cache(video_id, transcript)
        return transcript

    raise RuntimeError(
        "Could not retrieve transcript for video " + video_id +
        " via any method (YouTube API or Faster-Whisper)."
    )
