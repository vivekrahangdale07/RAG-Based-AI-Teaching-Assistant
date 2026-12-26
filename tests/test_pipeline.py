from rag.pipeline import RAGPipeline


class FakeRetriever:

    def __init__(self):
        self.chunks = []
        self.search_results = []
        self.store = self

    def index_documents(self, chunks):
        self.chunks = chunks

    def search(self, query, top_k=3, source=None):
        return self.search_results

    def search_hybrid(self, query, top_k=3, source=None):
        return self.search(query, top_k=top_k, source=source)


class FakeGenerator:

    def __init__(self):
        self.received_chunks = []

    def generate_answer(self, query, retrieved_chunks):
        self.received_chunks = retrieved_chunks
        return "Decision trees use decision rules to make predictions."


def test_pipeline_index_document(monkeypatch):

    monkeypatch.setattr(
        "rag.pipeline.Retriever",
        FakeRetriever
    )

    monkeypatch.setattr(
        "rag.pipeline.AnswerGenerator",
        FakeGenerator
    )

    pipeline = RAGPipeline(chunk_size=20, overlap=5)

    document = {
        "text": "[Page 1]\nMachine learning learns patterns from data.",
        "source": "notes.pdf",
        "type": "pdf",
        "metadata": {"page_count": 1}
    }

    chunks = pipeline.index_document(document)

    assert len(chunks) > 0
    assert len(pipeline.retriever.chunks) == len(chunks)
    assert chunks[0]["source"] == "notes.pdf"


def test_pipeline_ask_returns_answer_and_sources(monkeypatch):

    monkeypatch.setattr(
        "rag.pipeline.Retriever",
        FakeRetriever
    )

    monkeypatch.setattr(
        "rag.pipeline.AnswerGenerator",
        FakeGenerator
    )

    pipeline = RAGPipeline()

    pipeline.retriever.search_results = [
        {
            "chunk": {
                "text": "Decision trees use decision rules.",
                "source": "notes.pdf",
                "type": "pdf",
                "metadata": {
                    "page_numbers": [2]
                }
            },
            "score": 0.92
        }
    ]

    result = pipeline.ask(
        "How do decision trees make predictions?",
        top_k=2
    )

    assert isinstance(result, dict)
    assert "answer" in result
    assert "sources" in result

    assert result["answer"] == (
        "Decision trees use decision rules to make predictions."
    )

    assert len(result["sources"]) == 1
    assert result["sources"][0]["source"] == "notes.pdf"
    assert result["sources"][0]["score"] == 0.92
    assert result["sources"][0]["page_numbers"] == [2]


def test_pipeline_expands_adjacent_chunks(monkeypatch):

    monkeypatch.setattr(
        "rag.pipeline.Retriever",
        FakeRetriever
    )

    monkeypatch.setattr(
        "rag.pipeline.AnswerGenerator",
        FakeGenerator
    )

    pipeline = RAGPipeline()

    chunks = [
        {
            "chunk_id": 0,
            "text": "Introduction to machine learning.",
            "source": "lecture.mp4",
            "type": "video",
            "metadata": {"video_id": "video1"}
        },
        {
            "chunk_id": 1,
            "text": "Machine learning learns patterns from data.",
            "source": "lecture.mp4",
            "type": "video",
            "metadata": {"video_id": "video1"}
        },
        {
            "chunk_id": 2,
            "text": "Machine learning has different applications.",
            "source": "lecture.mp4",
            "type": "video",
            "metadata": {"video_id": "video1"}
        }
    ]

    pipeline.retriever.store.chunks = chunks

    pipeline.retriever.search_results = [
        {
            "chunk": chunks[1],
            "score": 0.92
        }
    ]

    pipeline.ask("What is machine learning?")

    received = pipeline.generator.received_chunks

    assert len(received) == 3