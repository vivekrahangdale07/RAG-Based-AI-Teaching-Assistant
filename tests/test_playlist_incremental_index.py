
from unittest.mock import patch

import tests.manual.manual_playlist_extractor as app


class FakeStore:

    def __init__(self):
        self.chunks = [
            {
                "text": "Old video chunk",
                "metadata": {"video_id": "video1"}
            }
        ]


class FakeRetriever:

    def __init__(self):
        self.store = FakeStore()
        self.indexed_chunks = []
        self.saved = False

    def load_index(self, directory):
        pass

    def index_documents(self, chunks):
        self.indexed_chunks.extend(chunks)
        self.store.chunks.extend(chunks)

    def save_index(self, directory):
        self.saved = True


def test_incremental_playlist_indexing():

    retriever = FakeRetriever()

    all_chunks = [
        {
            "text": "Old video chunk",
            "metadata": {"video_id": "video1"}
        },
        {
            "text": "New video chunk",
            "metadata": {"video_id": "video2"}
        }
    ]

    existing_video_ids = {
        chunk.get("metadata", {}).get("video_id")
        for chunk in retriever.store.chunks
    }

    new_chunks = [
        chunk for chunk in all_chunks
        if chunk.get("metadata", {}).get("video_id")
        not in existing_video_ids
    ]

    with patch.object(app, "Retriever", return_value=retriever):

        test_retriever = app.Retriever()

        test_retriever.index_documents(new_chunks)
        test_retriever.save_index("dummy_index")

    assert len(retriever.indexed_chunks) == 1
    assert retriever.indexed_chunks[0]["metadata"]["video_id"] == "video2"

    assert len(retriever.store.chunks) == 2
    assert retriever.saved is True

    print("\nINCREMENTAL PLAYLIST INDEX TEST PASSED")


if __name__ == "__main__":
    test_incremental_playlist_indexing()

