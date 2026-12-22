from doctrace.steps.verify import check_citations


def test_valid_citations_pass():
    check = check_citations("Revenue grew [1]. Costs fell [2][1].", source_count=2)

    assert check.cited == [1, 2]
    assert check.invalid == []


def test_citation_without_a_source_is_invalid():
    check = check_citations("Revenue grew [3].", source_count=2)

    assert check.invalid == [3]


def test_answer_without_citations_cites_nothing():
    assert check_citations("Revenue grew.", source_count=2).cited == []
