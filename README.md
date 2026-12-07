# YouTube Multi-Source Conversational RAG

AI application to ask questions across YouTube videos using Gemini 2.5 Flash + ChromaDB.

## Features
- Single video, playlist, or multiple URLs
- YouTube Transcript API with Faster-Whisper fallback
- Persistent ChromaDB vector store (no duplicates)
- Conversation memory for follow-up questions
- PDF and Markdown export
- Professional Streamlit UI

## Setup

### 1. Clone and install
```bash
git clone <your-repo>
cd YouTube-RAG
python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

### 2. Add API Key
Edit `.env`:
```
GEMINI_API_KEY=your_key_here
```
Get a free key at: https://aistudio.google.com/app/apikey

### 3. Install ffmpeg (for Whisper fallback)
```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# Mac
brew install ffmpeg

# Windows - download from https://ffmpeg.org/download.html
```

### 4. Run

**Streamlit UI:**
```bash
streamlit run app.py
```

**Terminal mode:**
```bash
python main.py
```

## Project Structure
```
YouTube-RAG/
├── app.py                  # Streamlit UI
├── main.py                 # Terminal runner
├── config.py               # All settings
├── .env                    # API keys (never commit)
├── requirements.txt
└── utils/
    ├── video_utils.py      # URL detection + metadata
    ├── transcript_utils.py # YouTube API + Whisper fallback
    ├── chunking.py         # Text splitting
    ├── embedding.py        # Gemini embeddings
    ├── vectordb.py         # ChromaDB operations
    ├── retriever.py        # Semantic search
    ├── rag.py              # Full RAG pipeline
    ├── memory.py           # Conversation memory
    └── pdf_export.py       # PDF + Markdown export
```

## Tech Stack
- **LLM:** Google Gemini 2.5 Flash (free tier)
- **Embeddings:** Gemini Embedding API (gemini-embedding-001)
- **Vector DB:** ChromaDB (persistent)
- **Transcripts:** YouTube Transcript API + Faster-Whisper
- **UI:** Streamlit
- **Export:** ReportLab (PDF)
