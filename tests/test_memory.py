"""MemoryStore: writing, deduping, and keyword search."""

import pytest

from memory import MemoryStore


@pytest.fixture
def store(tmp_path):
    """A fresh store in a throwaway file, so tests never touch memory.db."""
    return MemoryStore(path=tmp_path / "test.db")


def test_write_then_read_back(store):
    store.write("the project uses Python 3.12", source="test")
    assert store.count() == 1
    assert store.all()[0]["content"] == "the project uses Python 3.12"


def test_write_returns_an_id(store):
    assert isinstance(store.write("a fact"), int)


def test_identical_content_is_not_stored_twice(store):
    first = store.write("the sky is blue")
    second = store.write("the sky is blue")
    assert first == second
    assert store.count() == 1


def test_content_is_stripped_before_storing(store):
    store.write("  padded fact  ")
    assert store.all()[0]["content"] == "padded fact"


def test_whitespace_counts_as_the_same_fact(store):
    """Stripping happens before the dedupe check, so these collapse."""
    store.write("same fact")
    store.write("   same fact\n")
    assert store.count() == 1


def test_empty_content_is_refused(store):
    with pytest.raises(ValueError, match="empty"):
        store.write("   ")


def test_source_is_recorded(store):
    store.write("a fact", source="librarian")
    assert store.all()[0]["source"] == "librarian"


def test_source_is_not_searchable(store):
    """source is UNINDEXED: searching for it must not match the fact."""
    store.write("nothing about birds here", source="ornithologist")
    assert store.search("ornithologist") == []


def test_search_finds_a_shared_word(store):
    store.write("the project requires Python 3.11")
    hits = store.search("python")
    assert len(hits) == 1
    assert "Python" in hits[0]["content"]


def test_search_is_case_insensitive(store):
    store.write("The Project Uses SQLite")
    assert store.search("sqlite")


def test_search_with_no_match_returns_empty(store):
    store.write("a fact about cheese")
    assert store.search("submarines") == []


def test_punctuation_in_a_query_does_not_crash(store):
    """FTS5 reads punctuation as query syntax, so it is stripped first.
    Without that, every one of these raises an OperationalError."""
    store.write("the status is phase two")
    for query in ["what's the status?", "status -- now", 'status "quoted', "status*", "(status)", "status AND"]:
        assert store.search(query), f"query {query!r} found nothing"


def test_a_query_of_only_punctuation_returns_empty(store):
    store.write("a fact")
    assert store.search("?!...") == []


def test_tokens_are_ored_so_partial_overlap_matches(store):
    store.write("the agent loop is in agent.py")
    # only "loop" overlaps; AND would find nothing
    assert store.search("where is the loop defined")


def test_search_respects_the_limit(store):
    for i in range(10):
        store.write(f"fact number {i} about python")
    assert len(store.search("python", limit=3)) == 3


def test_results_carry_a_relevance_score(store):
    store.write("python python python")
    assert "score" in store.search("python")[0]


def test_all_is_newest_first(store):
    store.write("older")
    store.write("newer")
    assert store.all()[0]["content"] == "newer"


def test_forget_all_empties_the_store(store):
    store.write("a fact")
    store.forget_all()
    assert store.count() == 0


def test_the_store_persists_across_connections(tmp_path):
    """The point of the whole file: a fact outlives the process that wrote it."""
    path = tmp_path / "persist.db"
    MemoryStore(path=path).write("survives")
    assert MemoryStore(path=path).search("survives")


def test_keyword_search_misses_a_synonym(store):
    """Documents the known limitation rather than pretending it is absent.
    When semantic search lands, this test should start failing - that is the
    signal it worked, and the moment to flip it to an assertion that it hits."""
    store.write("the project is written in Python")
    assert store.search("programming language") == []
