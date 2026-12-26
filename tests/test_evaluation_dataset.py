
import json
from pathlib import Path


def test_evaluation_dataset():
    path = Path("tests/evaluation_dataset.json")

    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    assert len(data) == 18

    required_keys = {
        "id",
        "question",
        "expected_answer",
        "expected_sources",
        "type"
    }

    for item in data:
        assert required_keys.issubset(item.keys())
        assert item["question"].strip()
        assert item["expected_answer"].strip()
        assert isinstance(item["expected_sources"], list)


def test_unique_ids():
    with open("tests/evaluation_dataset.json", encoding="utf-8") as file:
        data = json.load(file)

    ids = [item["id"] for item in data]
    assert len(ids) == len(set(ids))
