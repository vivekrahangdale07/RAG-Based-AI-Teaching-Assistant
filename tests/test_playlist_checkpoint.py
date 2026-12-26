
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import tests.manual.manual_playlist_extractor as app


class FakeRetriever:

    def __init__(self):
        self.store = type("Store", (), {"chunks": []})()

    def index_documents(self, chunks):
        self.store.chunks.extend(chunks)

    def save_index(self, directory):
        pass


def test_checkpoint_resume():

    with tempfile.TemporaryDirectory() as temp:

        temp_dir = Path(temp)

        playlist_file = temp_dir / "playlist.json"
        documents_file = temp_dir / "documents.json"
        failed_file = temp_dir / "failed_videos.json"

        playlist = {
            "playlist_id": "playlist123",
            "playlist_title": "Test Playlist",
            "total_videos": 2,
            "videos": [
                {
                    "video_id": "video1",
                    "title": "Already Extracted",
                    "url": "https://www.youtube.com/watch?v=video1"
                },
                {
                    "video_id": "video2",
                    "title": "Pending Video",
                    "url": "https://www.youtube.com/watch?v=video2"
                }
            ]
        }

        existing_document = {
            "text": "Existing transcript",
            "metadata": {"video_id": "video1"}
        }

        playlist_file.write_text(
            json.dumps(playlist), encoding="utf-8"
        )

        documents_file.write_text(
            json.dumps([existing_document]), encoding="utf-8"
        )

        failed_file.write_text("[]", encoding="utf-8")

        extracted_document = {
            "text": "New transcript",
            "metadata": {
                "video_id": "video2"
            }
        }

        def fake_chunk_document(document, chunk_size, overlap):
            return [{
                "text": document["text"],
                "metadata": document["metadata"]
            }]

        with (
            patch.object(app, "CHECKPOINT_DIR", temp_dir),
            patch.object(app, "PLAYLIST_FILE", playlist_file),
            patch.object(app, "DOCUMENTS_FILE", documents_file),
            patch.object(app, "FAILED_FILE", failed_file),
            patch.object(app, "INDEX_DIR", temp_dir / "index"),
            patch.object(
                app, "extract_document",
                return_value=extracted_document
            ) as mock_extract,
            patch.object(
                app, "chunk_document",
                side_effect=fake_chunk_document
            ),
            patch.object(app, "Retriever", FakeRetriever),
            patch("builtins.input", return_value=(
                "https://www.youtube.com/playlist?list=playlist123"
            ))
        ):
            app.main()

            assert mock_extract.call_count == 1
            assert mock_extract.call_args.args[0]["video_id"] == "video2"

        saved_documents = json.loads(
            documents_file.read_text(encoding="utf-8")
        )

        assert len(saved_documents) == 2

        print("\nCHECKPOINT RESUME TEST PASSED")


if __name__ == "__main__":
    test_checkpoint_resume()

