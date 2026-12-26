
import numpy as np
import pytest

from rag.vector_store import VectorStore


def test_add_chunks_and_embeddings():
    store = VectorStore()

    chunks = [
        {"text": "Machine learning"},
        {"text": "Python programming"}
    ]

    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    store.add(chunks, embeddings)

    assert len(store.chunks) == 2
    assert store.embeddings.shape == (2, 2)


def test_similarity_search():
    store = VectorStore()

    chunks = [
        {"text": "Machine learning"},
        {"text": "Python programming"},
        {"text": "Deep learning"}
    ]

    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.9, 0.1]
    ])

    store.add(chunks, embeddings)

    query = np.array([1.0, 0.0])

    results = store.search(query, top_k=2)

    assert len(results) == 2
    assert results[0]["chunk"]["text"] == "Machine learning"
    assert results[0]["score"] == pytest.approx(1.0)


def test_search_empty_store():
    store = VectorStore()

    with pytest.raises(ValueError, match="empty"):
        store.search(np.array([1.0, 0.0]))


def test_add_empty_chunks():
    store = VectorStore()

    with pytest.raises(ValueError, match="empty"):
        store.add([], np.empty((0, 2)))


def test_embedding_dimension_mismatch():
    store = VectorStore()

    chunks = [{"text": "Machine learning"}]
    embeddings = np.array([[1.0, 0.0]])

    store.add(chunks, embeddings)

    with pytest.raises(ValueError, match="dimensions"):
        store.add(
            [{"text": "Python"}],
            np.array([[1.0, 0.0, 0.0]])
        )


def test_vector_store_persistence(tmp_path):
    store = VectorStore()

    chunks = [
        {"text": "Machine learning"},
        {"text": "Python programming"}
    ]

    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    store.add(chunks, embeddings)

    store.save(tmp_path)

    new_store = VectorStore()
    new_store.load(tmp_path)

    assert len(new_store.chunks) == 2
    assert np.array_equal(new_store.embeddings, embeddings)
    assert new_store.chunks == chunks

    results = new_store.search(
        np.array([1.0, 0.0]),
        top_k=1
    )

    assert results[0]["chunk"]["text"] == "Machine learning"
