
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import tests.manual.manual_playlist_extractor as app


def test_ip_block_handling():

    with tempfile.TemporaryDirectory() as temp:

        temp_dir = Path(temp)

        playlist_file = temp_dir / "playlist.json"
        documents_file = temp_dir / "documents.json"
        failed_file = temp_dir / "failed_videos.json"

        playlist = {
            "playlist_id": "playlist123",
            "playlist_title": "Test Playlist",
            "total_videos": 3,
            "videos": [
                {
                    "video_id": "video1",
                    "title": "Video 1",
                    "url": "https://www.youtube.com/watch?v=video1"
                },
                {
                    "video_id": "video2",
                    "title": "Video 2",
                    "url": "https://www.youtube.com/watch?v=video2"
                },
                {
                    "video_id": "video3",
                    "title": "Video 3",
                    "url": "https://www.youtube.com/watch?v=video3"
                }
            ]
        }

        playlist_file.write_text(
            json.dumps(playlist), encoding="utf-8"
        )

        documents_file.write_text("[]", encoding="utf-8")
        failed_file.write_text("[]", encoding="utf-8")

        with (
            patch.object(app, "CHECKPOINT_DIR", temp_dir),
            patch.object(app, "PLAYLIST_FILE", playlist_file),
            patch.object(app, "DOCUMENTS_FILE", documents_file),
            patch.object(app, "FAILED_FILE", failed_file),
            patch.object(app, "INDEX_DIR", temp_dir / "index"),
            patch.object(
                app,
                "extract_document",
                side_effect=app.RequestBlocked("IP blocked")
            ) as mock_extract,
            patch("builtins.input", return_value=(
                "https://www.youtube.com/playlist?list=playlist123"
            ))
        ):

            app.main()

            # Only first video should be attempted
            assert mock_extract.call_count == 1

        failed_videos = json.loads(
            failed_file.read_text(encoding="utf-8")
        )

        assert len(failed_videos) == 1
        assert failed_videos[0]["video_id"] == "video1"

        saved_documents = json.loads(
            documents_file.read_text(encoding="utf-8")
        )

        assert len(saved_documents) == 0

        print("\nIP BLOCK HANDLING TEST PASSED")


if __name__ == "__main__":
    test_ip_block_handling()

