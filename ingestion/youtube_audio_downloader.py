
import tempfile
from pathlib import Path
import yt_dlp


def download_youtube_audio(url):

    temp_dir = tempfile.mkdtemp(prefix="rag_youtube_")

    output_template = str(
        Path(temp_dir) / "audio.%(ext)s"
    )

    options = {
    "format": "bestaudio/best",
    "outtmpl": output_template,
    "noplaylist": True,
    "quiet": True,
    "no_warnings": True,
    "js_runtimes": {
        "node": {}
    },
    "remote_components": [
        "ejs:github"
    ]
}

    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            ydl.download([url])

        audio_files = list(Path(temp_dir).glob("audio.*"))

        if not audio_files:
            raise RuntimeError("YouTube audio download produced no file.")

        return str(audio_files[0])

    except Exception:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
