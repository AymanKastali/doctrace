from doctrace.engine.stages.query_transformation.preserved_terms import drops_preserved_terms


def test_kept_terms_pass() -> None:
    assert not drops_preserved_terms(
        'What did "Project Atlas" spend in 2023?', 'How much did "project atlas" spend in 2023?'
    )


def test_dropped_number_is_caught() -> None:
    assert drops_preserved_terms("Revenue in 2023?", "Revenue last year?")


def test_dropped_quote_is_caught() -> None:
    assert drops_preserved_terms('Explain "force majeure"', "Explain the clause")


def test_dropped_curly_quote_is_caught() -> None:
    assert drops_preserved_terms("Explain “force majeure”", "Explain the clause")


def test_number_must_match_whole() -> None:
    assert drops_preserved_terms("What does section 3 say?", "What does section 2023 say?")
    assert not drops_preserved_terms("Is 4.5% the rate?", "Is the rate 4.5%?")


def test_number_at_sentence_end_is_kept() -> None:
    assert not drops_preserved_terms(
        "What does section 3 say?", "What does the report say in section 3."
    )


def test_apostrophes_are_not_quotes() -> None:
    assert not drops_preserved_terms(
        "What's the company's policy on 'remote work'?",
        "What is the company policy on remote work?",
    )


def test_no_terms_never_drops() -> None:
    assert not drops_preserved_terms("Who wrote it?", "Who wrote the handbook?")
