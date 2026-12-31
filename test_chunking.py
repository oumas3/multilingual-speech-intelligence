import pytest

from src.chunking import create_chunks


def test_empty_text():
    assert create_chunks("") == []


def test_short_text():
    assert create_chunks("Hello world") == ["Hello world"]


def test_whitespace_only():
    assert create_chunks("   ") == []


def test_chunk_overlap():
    chunks = create_chunks(
        "abcdefghij",
        chunk_size=4,
        overlap=1
    )

    assert chunks == ["abcd", "defg", "ghij"]


def test_maximum_chunk_size():
    chunks = create_chunks(
        "a" * 1000,
        chunk_size=100,
        overlap=20
    )

    assert all(len(chunk) <= 100 for chunk in chunks)


@pytest.mark.parametrize("chunk_size, overlap", [
    (0, 0),
    (-1, 0),
    (100, -1),
    (100, 100),
    (100, 200)
])
def test_invalid_parameters(chunk_size, overlap):
    with pytest.raises(ValueError):
        create_chunks("Example text", chunk_size, overlap)
