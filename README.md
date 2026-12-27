# EduMind AI — RAG-Based AI Teaching Assistant

EduMind AI is an AI-powered teaching assistant that answers questions using uploaded study materials and educational YouTube content. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information and generate context-grounded answers with source references.

## Features

- **Multi-format ingestion:** PDF, PPT/PPTX, audio, video, and YouTube videos.
- **YouTube playlists:** Extract and index content from multiple playlist videos.
- **Gemini embeddings:** Semantic retrieval using Google's `gemini-embedding-001` model with 768-dimensional embeddings.
- **Context expansion:** Includes adjacent chunks to preserve relevant context.
- **Grounded answer generation:** Uses Google Gemini to answer questions from retrieved study materials.
- **Source citations:** Provides document page references and YouTube timestamps.
- **Video recommendations:** Recommends videos based on actual topic coverage.
- **Hallucination control:** Abstains when the provided material does not contain the requested information.
- **Evaluation framework:** Supports retrieval and answer-quality evaluation.
- **Web interface:** Flask-based interface for uploading materials and asking questions.
- **Authentication:** HTTP Basic Authentication with environment-based credentials.

## Tech Stack

| Component | Technology |
|---|---|
| Backend | Python, Flask |
| Answer generation | Google Gemini API |
| Embeddings | Gemini Embedding API |
| Vector storage | NumPy |
| Document processing | PyMuPDF, python-pptx |
| Audio transcription | OpenAI Whisper |
| YouTube processing | yt-dlp, YouTube Transcript API |
| Media processing | FFmpeg |
| Testing | pytest |
| Frontend | HTML, CSS, JavaScript |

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
├── uploads/
├── transcripts/
├── vector_data_gemini/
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

Install FFmpeg and make sure it is available in your system PATH. Audio and video processing require it.

### 5. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
APP_USERNAME=your_username
APP_PASSWORD=your_strong_password
```

Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/).

**Security:** Never commit your `.env` file, API keys, or application credentials to GitHub.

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

## Retrieval and Answer Generation

The application follows a RAG workflow:

1. **Ingestion:** Extracts text from documents, presentations, audio, video, and YouTube content.
2. **Chunking:** Splits extracted content into smaller chunks while preserving source metadata.
3. **Embedding:** Generates document embeddings using Gemini Embedding API.
4. **Storage:** Saves chunks and their embeddings in the local vector index.
5. **Retrieval:** Converts the user's question into a query embedding and retrieves relevant chunks using semantic similarity.
6. **Context expansion:** Adds surrounding context where appropriate.
7. **Answer generation:** Sends retrieved context to Gemini to generate a grounded response.
8. **Source references:** Returns relevant document pages or video timestamps.

Document and query embeddings use separate retrieval task types: `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY`.

## Important Notes

- The application uses `vector_data_gemini/` as its active vector index.
- Vector data, uploaded files, and generated transcripts are stored locally and excluded from Git.
- A fresh installation without an existing vector index requires uploading and indexing study materials again.
- Whisper may download model weights on first use.
- A valid Gemini API key is required.
- `APP_USERNAME` and `APP_PASSWORD` are required to access the application.
- Local uploaded files and vector indexes are not automatically persistent on temporary cloud storage.

## Deployment Status

The application has been tested locally. It was previously exposed through a temporary Cloudflare Quick Tunnel.

**Permanent cloud deployment is still pending.** A temporary tunnel is not production hosting; it depends on the local machine, server process, and internet connection remaining active.

Deployment must also account for memory usage during embedding generation and audio/video processing.

## Future Improvements

- Permanent cloud deployment
- Persistent cloud storage
- Improved retrieval evaluation
- Optimized memory usage
- Better scalability for large documents and YouTube playlists

## Author

Developed as an AI and Data Science project.

GitHub: [vivekrahangdale07](https://github.com/vivekrahangdale07)
