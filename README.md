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
├── requirements.txt
├── .env
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/vivekrahangdale07/RAG-Based-AI-Teaching-Assistant.git
cd "RAG Based AI Teaching Asistant"
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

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
```

Never commit your actual API key.

### 6. Run the application

```bash
python app.py
```

Open the local URL displayed in your terminal.

## Running Tests

Run the automated test suite:

```bash
pytest -v
```

## Current Status

The core RAG pipeline, multi-format ingestion, retrieval, answer generation, source references, YouTube playlist support, and evaluation framework have been implemented.

The project is undergoing final cleanup and deployment preparation.

## Future Improvements

- Production deployment
- Persistent cloud storage
- Improved retrieval evaluation
- Better scalability for large documents and playlists

## Author

Developed as an AI and Data Science project.

