
from rag.time_utils import format_timestamp


def test_seconds_to_timestamp():
    assert format_timestamp(276.8) == "00:04:36"
    assert format_timestamp(309.8) == "00:05:09"
    assert format_timestamp(53.6) == "00:00:53"


def test_hours_to_timestamp():
    assert format_timestamp(3661) == "01:01:01"


def test_zero_timestamp():
    assert format_timestamp(0) == "00:00:00"
