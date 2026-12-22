from doctrace.steps.rerank import MIN_RELEVANCE, TOP_K, select_most_relevant


def test_keeps_relevant_candidates_best_first_with_their_new_score(make_source):
    candidates = [make_source("a", score=0.9), make_source("b", score=0.1)]

    kept = select_most_relevant(candidates, [0.4, 0.8])

    assert [source.chunk.text for source in kept] == ["b", "a"]
    assert [source.score for source in kept] == [0.8, 0.4]


def test_drops_candidates_below_the_relevance_gate(make_source):
    candidates = [make_source("a"), make_source("b")]

    kept = select_most_relevant(candidates, [MIN_RELEVANCE, MIN_RELEVANCE / 2])

    assert [source.chunk.text for source in kept] == ["a"]


def test_keeps_at_most_top_k(make_source):
    candidates = [make_source(str(number)) for number in range(TOP_K + 3)]

    kept = select_most_relevant(candidates, [0.9] * len(candidates))

    assert len(kept) == TOP_K
