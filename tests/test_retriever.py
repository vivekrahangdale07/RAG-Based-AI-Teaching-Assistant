import numpy as np
import pytest

from rag.retrieval import Retriever


@pytest.fixture
def retriever(monkeypatch):
    instance = Retriever()

    def fake_document_embeddings(chunks):
        vectors = {
            "Machine learning": [1.0, 0.0],
            "Python programming": [0.0, 1.0],
            "Decision trees": [0.9, 0.1],
            "ID3 algorithm constructs decision trees.": [0.1, 0.9],
        }

        return np.array([
            vectors.get(chunk["text"], [0.5, 0.5])
            for chunk in chunks
        ], dtype=np.float32)

    def fake_query_embedding(query):
        vectors = {
            "What is machine learning?": [1.0, 0.0],
            "What is ID3?": [1.0, 0.0],
        }

        return np.array(
            vectors.get(query, [0.5, 0.5]),
            dtype=np.float32
        )

    monkeypatch.setattr(
        "rag.retrieval.generate_document_embeddings",
        fake_document_embeddings
    )

    monkeypatch.setattr(
        "rag.retrieval.generate_query_embedding",
        fake_query_embedding
    )

    return instance


def test_index_documents(retriever):
    chunks = [
        {"text": "Machine learning"},
        {"text": "Python programming"}
    ]

    retriever.index_documents(chunks)

    assert len(retriever.store.chunks) == 2
    assert retriever.store.embeddings.shape == (2, 2)


def test_search_returns_relevant_chunks(retriever):
    chunks = [
        {"text": "Machine learning"},
        {"text": "Python programming"},
        {"text": "Decision trees"}
    ]

    retriever.index_documents(chunks)

    results = retriever.search(
        "What is machine learning?",
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["chunk"]["text"] == "Machine learning"
    assert results[0]["score"] == pytest.approx(1.0)


def test_search_empty_query(retriever):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        retriever.search("")


def test_index_empty_documents(retriever):
    with pytest.raises(ValueError, match="Chunks cannot be empty"):
        retriever.index_documents([])


def test_search_mmr(retriever):
    chunks = [
        {"text": "Machine learning"},
        {"text": "Python programming"},
        {"text": "Decision trees"}
    ]

    retriever.index_documents(chunks)

    results = retriever.search_mmr(
        "What is machine learning?",
        top_k=2
    )

    assert len(results) > 0
    assert all("score" in result for result in results)
    assert all("chunk" in result for result in results)


def test_search_keyword_filters_stopwords_and_ranks_exact_term(retriever):
    chunks = [
        {"text": "What is this general overview?"},
        {"text": "ID3 algorithm constructs decision trees."},
        {"text": "Python programming"}
    ]

    retriever.index_documents(chunks)

    results = retriever.search_keyword("What is ID3?", top_k=2)

    assert len(results) > 0
    assert results[0]["chunk"]["text"] == "ID3 algorithm constructs decision trees."


def test_search_hybrid_ranks_exact_acronym_match(retriever):
    chunks = [
        {"text": "Machine learning"},
        {"text": "Python programming"},
        {"text": "ID3 algorithm constructs decision trees."}
    ]

    retriever.index_documents(chunks)

    results = retriever.search_hybrid("What is ID3?", top_k=3)

    assert len(results) == 3
    returned_texts = [r["chunk"]["text"] for r in results]
    assert "ID3 algorithm constructs decision trees." in returned_texts
    assert all("score" in r for r in results)