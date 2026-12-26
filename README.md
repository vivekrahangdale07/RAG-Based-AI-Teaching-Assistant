# RAG-Based AI Teaching Assistant

An AI-powered teaching assistant that answers questions using uploaded study materials and YouTube educational videos. It uses Retrieval-Augmented Generation (RAG) to provide context-grounded answers with relevant source references and video timestamps.

## Features

- **Multi-format ingestion:** Supports PDF, PPT/PPTX, audio, video, and YouTube content.
- **YouTube playlists:** Extract and index multiple videos from a playlist.
- **Semantic search:** Retrieve relevant educational content using embeddings.
- **Context expansion:** Include adjacent chunks to preserve context.
- **Grounded answers:** Generate answers using retrieved study materials through Google Gemini.
- **Source references:** Display document pages and video timestamps.
- **Video recommendations:** Identify relevant videos based on whether they actually explain a topic.
- **Hallucination control:** Abstain when the supplied material does not contain the requested information.
- **Evaluation:** Evaluate retrieval and answer quality using precision, recall, faithfulness, relevancy, and completeness.
- **Web interface:** Flask-based interface for uploading materials and asking questions.
- **Authentication:** Basic HTTP authentication for protecting the web application.

## Tech Stack

- Python
- Flask
- Sentence Transformers
- NumPy
- Google Gemini API
- Whisper
- FFmpeg
- yt-dlp
- PyMuPDF
- python-pptx
- pytest
- HTML, CSS, JavaScript

## Project Structure

```text
RAG-Based-AI-Teaching-Assistant/
│
├── app.py
├── ingestion/
├── rag/
├── templates/
├── static/
├── tests/
│   ├── manual/
│   └── evaluation_dataset.json
│
├── uploads/              # Local uploaded files
├── transcripts/          # Generated transcripts
├── vector_data/          # Local vector database
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/vivekrahangdale07/RAG-Based-AI-Teaching-Assistant.git

cd RAG-Based-AI-Teaching-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install FFmpeg

Install FFmpeg and ensure it is available in your system PATH.

### 5. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
APP_USERNAME=admin
APP_PASSWORD=ada123!
```

Never commit your actual API key or credentials.

### 6. Run the application

```bash
python app.py
```

Open the local URL displayed in your terminal.

## Running Tests

Run the automated test suite:

```bash
python -m pytest -v
```

## Important Notes

- The vector database and uploaded study materials are stored locally and are excluded from Git.
- On a fresh installation, upload and index your study materials again.
- Whisper may download its model weights on first use.
- A valid Google Gemini API key is required for answer generation.
- Audio and video processing requires FFmpeg.

## Current Status

The core RAG pipeline, multi-format ingestion, semantic retrieval, answer generation, source references, YouTube playlist support, and evaluation framework have been implemented.

The application has been tested locally and exposed publicly using a temporary Cloudflare Quick Tunnel.

**Note:** The Quick Tunnel is not permanent hosting. The application remains accessible only while the local server, tunnel process, PC, and internet connection are running.

## Future Improvements

- Permanent cloud deployment
- Persistent cloud storage
- Improved retrieval evaluation
- Better scalability for large documents and playlists

## Author

Developed as an AI and Data Science project.