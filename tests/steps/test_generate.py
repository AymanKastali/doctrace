from doctrace.steps.generate import build_prompt


def test_prompt_numbers_sources_with_file_and_page(make_source):
    prompt = build_prompt("Why?", [make_source("first", page=3), make_source("second", page=7)])

    assert "[1] (report.pdf, page 3)\nfirst" in prompt
    assert "[2] (report.pdf, page 7)\nsecond" in prompt
    assert prompt.endswith("<question>\nWhy?\n</question>")
