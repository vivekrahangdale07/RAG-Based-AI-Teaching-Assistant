
from rag.retrieval import Retriever

import numpy as np 
class FakeGenerator:

    def generate_recommendation_reason(
        self, query, video_title, retrieved_chunks
    ):
        if "Statistics Roadmap" in video_title:
            return {
                "status": "RELEVANT",
                "reason": "The video explains the statistics roadmap.",
                "relevant_chunk_indices": [1],
                "evidence": [
        {
            "chunk_index": 1,
            "quote": "Complete statistics roadmap for beginners."
        }
    ]
}

        return {
    "status": "PARTIALLY_RELEVANT",
    "reason": "The video mentions the topic.",
    "relevant_chunk_indices": [1],
    "evidence": [
        {
            "chunk_index": 1,
            "quote": "Central tendency is an important statistics topic."
        }
    ]
}


def test_search_videos_classification_and_timestamp(monkeypatch):

    retriever = Retriever()
    retriever.generator = FakeGenerator()

    chunks = [
        {
            "text": "Complete statistics roadmap for beginners.",
            "source": "playlist",
            "type": "youtube",
            "metadata": {
                "video_id": "abc123",
                "video_title": "Statistics Roadmap",
                "playlist_title": "Maths for Machine Learning",
                "start_time": 65.0,
                "end_time": 90.0
            }
        },
        {
            "text": "Central tendency is an important statistics topic.",
            "source": "playlist",
            "type": "youtube",
            "metadata": {
                "video_id": "xyz789",
                "video_title": "Statistics Introduction",
                "playlist_title": "Maths for Machine Learning",
                "start_time": 125.0,
                "end_time": 150.0
            }
        }
    ]

    retriever.store.chunks = chunks
    retriever.store.embeddings = [[1.0, 0.0], [0.9, 0.1]]

    def fake_query_embedding(query):
        return np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(
    "rag.retrieval.generate_query_embedding",
    fake_query_embedding
)

    def fake_search(query_embedding, top_k=3):
        return [
            {"chunk": chunks[0], "score": 0.95},
            {"chunk": chunks[1], "score": 0.85}
        ]

    monkeypatch.setattr(
        retriever.store,
        "search",
        fake_search
    )

    results = retriever.search_videos(
    query="Which video explains the difference between population and sample?",
    top_k=3,
    chunks_per_video=10
)

    relevant = results["relevant_videos"]
    partial = results["partially_relevant_videos"]

    assert len(relevant) == 1
    assert len(partial) == 1

    assert relevant[0]["status"] == "RELEVANT"
    assert partial[0]["status"] == "PARTIALLY_RELEVANT"

    assert relevant[0]["video_id"] == "abc123"
    assert relevant[0]["evidence"][0]["quote"] == (
    "Complete statistics roadmap for beginners."
)

    assert partial[0]["evidence"][0]["chunk_index"] == 1

    assert relevant[0]["chunks"][0]["timestamp_url"] == (
        "https://www.youtube.com/watch?v=abc123&t=65s"
    )


def test_search_videos_rejects_empty_query():

    retriever = Retriever()

    import pytest

    with pytest.raises(ValueError):
        retriever.search_videos("")


def test_search_videos_rejects_empty_store():

    retriever = Retriever()

    import pytest

    with pytest.raises(ValueError):
        retriever.search_videos("Explain statistics")
