
from rag.generator import AnswerGenerator


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def generate_content(self, model, contents):
        return FakeResponse(
            "Machine Learning enables computers to learn patterns from data."
        )


class FakeClient:
    def __init__(self):
        self.models = FakeModels()


def test_generate_answer_with_context():
    generator = AnswerGenerator.__new__(AnswerGenerator)
    generator.client = FakeClient()
    generator.model = "test-model"

    chunks = [{
        "chunk": {
            "text": "Machine Learning learns patterns from data."
        },
        "score": 0.90
    }]

    answer = generator.generate_answer(
        "What is Machine Learning?", chunks
    )

    assert answer == (
        "Machine Learning enables computers to learn patterns from data."
    )


def test_generate_answer_with_empty_context():
    generator = AnswerGenerator.__new__(AnswerGenerator)

    answer = generator.generate_answer(
        "What is Machine Learning?", []
    )

    assert answer == (
        "I could not find relevant information in your study material."
    )


def test_generate_answer_passes_context_to_gemini():
    generator = AnswerGenerator.__new__(AnswerGenerator)
    generator.client = FakeClient()
    generator.model = "test-model"

    chunks = [{
        "chunk": {
            "text": "Decision trees use decision rules."
        },
        "score": 0.95
    }]

    answer = generator.generate_answer(
        "How do decision trees work?", chunks
    )

    assert isinstance(answer, str)
    assert len(answer) > 0


def test_recommendation_evidence_quote_validation():
    generator = AnswerGenerator.__new__(AnswerGenerator)

    transcript = (
        "Population means the entire group under study. "
        "A sample is a smaller subset selected from that population."
    )

    assert generator._validate_evidence_quote(
        transcript,
        "Population means the entire group under study."
    ) is True

    assert generator._validate_evidence_quote(
        transcript,
        "Population means a small selected group."
    ) is False

    assert generator._validate_evidence_quote(
        transcript, ""
    ) is False


def test_recommendation_evidence_parser_accepts_exact_quote():
    generator = AnswerGenerator.__new__(AnswerGenerator)

    generator._generate_content_with_retry = lambda prompt: FakeResponse(
        """STATUS: RELEVANT

REASON: The video explains population.

RELEVANT_CHUNKS: 1

EVIDENCE:
1 | Population means the entire group under study."""
    )

    chunks = [{
        "chunk": {
            "text": "Population means the entire group under study."
        }
    }]

    result = generator.generate_recommendation_reason(
        "Explain population", "Statistics Lecture", chunks
    )

    assert result["status"] == "RELEVANT"
    assert result["relevant_chunk_indices"] == [1]
    assert result["evidence"][0]["quote"] == (
        "Population means the entire group under study."
    )


def test_recommendation_evidence_parser_rejects_fake_quote():
    generator = AnswerGenerator.__new__(AnswerGenerator)

    generator._generate_content_with_retry = lambda prompt: FakeResponse(
        """STATUS: RELEVANT

REASON: The video explains population.

RELEVANT_CHUNKS: 1

EVIDENCE:
1 | Population means a small selected group."""
    )

    chunks = [{
        "chunk": {
            "text": "Population means the entire group under study."
        }
    }]

    result = generator.generate_recommendation_reason(
        "Explain population", "Statistics Lecture", chunks
    )

    assert result["status"] == "NOT_RELEVANT"
    assert result["relevant_chunk_indices"] == []
    assert result["evidence"] == []
