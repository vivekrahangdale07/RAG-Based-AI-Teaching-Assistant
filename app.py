
import os
import hmac
from pathlib import Path
from flask import (
    Flask, request, jsonify, render_template,
    Response
)

from rag.pipeline import RAGPipeline
from ingestion.document_loader import load_document, load_youtube
from ingestion.playlist_extractor import extract_playlist_transcripts

from dotenv import load_dotenv

load_dotenv()
from importlib.metadata import version

print(
    "YOUTUBE TRANSCRIPT API VERSION:",
    version("youtube-transcript-api")
)


app = Flask(__name__)

@app.before_request
def require_auth():

    username = os.environ.get("APP_USERNAME")
    password = os.environ.get("APP_PASSWORD")

    # Fail closed: credentials missing means app is inaccessible.
    if not username or not password:
        return "Server authentication is not configured.", 503

    auth = request.authorization

    if (
        not auth
        or not hmac.compare_digest(auth.username or "", username)
        or not hmac.compare_digest(auth.password or "", password)
    ):
        return Response(
            "Authentication required.",
            401,
            {"WWW-Authenticate": 'Basic realm="EduMind AI"'}
        )

UPLOAD_FOLDER = Path("uploads")
VECTOR_FOLDER = Path("vector_data_gemini")

UPLOAD_FOLDER.mkdir(exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Create one persistent pipeline instance.
pipeline = RAGPipeline()

# Load existing vector index if available.
try:
    pipeline.load(str(VECTOR_FOLDER))
    print("Existing vector index loaded.")

except FileNotFoundError:
    print("No existing vector index found. Starting fresh.")


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_file():

    if "file" not in request.files:
        return jsonify({"error": "No file provided."}), 400

    file = request.files["file"]

    if not file.filename:
        return jsonify({"error": "No file selected."}), 400

    file_path = UPLOAD_FOLDER / Path(file.filename).name

    try:
        file.save(file_path)

        document = load_document(file_path)

        chunks = pipeline.replace_document(document)

        pipeline.save(str(VECTOR_FOLDER))

        return jsonify({
            "message": "Document uploaded and indexed successfully.",
            "source": document.get("source"),
            "total_chunks": len(chunks)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/youtube", methods=["POST"])
def add_youtube():

    data = request.get_json(silent=True) or {}
    url = data.get("url", "").strip()

    if not url:
        return jsonify({"error": "YouTube URL is required."}), 400

    try:
        document = load_youtube(url)

        chunks = pipeline.index_document(document)

        pipeline.save(str(VECTOR_FOLDER))

        return jsonify({
            "message": "YouTube video indexed successfully.",
            "total_chunks": len(chunks)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/playlist", methods=["POST"])
def add_playlist():

    data = request.get_json(silent=True) or {}

    url = data.get("url", "").strip()
    max_videos = data.get("max_videos")

    if not url:
        return jsonify({"error": "Playlist URL is required."}), 400

    try:
        result = extract_playlist_transcripts(
            url,
            max_videos=max_videos
        )

        total_chunks = 0

        for document in result["documents"]:
            chunks = pipeline.index_document(document)
            total_chunks += len(chunks)

        if total_chunks:
            pipeline.save(str(VECTOR_FOLDER))

        return jsonify({
            "message": "Playlist processing completed.",
            "playlist_title": result["playlist"]["playlist_title"],
            "processed_videos": len(result["documents"]),
            "failed_videos": result["failed_videos"],
            "total_chunks": total_chunks
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/ask", methods=["POST"])
def ask_question():

    data = request.get_json(silent=True) or {}

    query = data.get("query", "").strip()

    if not query:
        return jsonify({"error": "Question is required."}), 400

    try:
        result = pipeline.ask(query)

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    import os

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )