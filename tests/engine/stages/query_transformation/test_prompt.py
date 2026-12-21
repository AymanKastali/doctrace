from doctrace.engine.stages.query_transformation.models import HistoryTurn
from doctrace.engine.stages.query_transformation.prompt import build_messages


def test_user_text_stays_out_of_system_message() -> None:
    messages = build_messages(
        "Q-SENTINEL", [HistoryTurn(question="H-SENTINEL", answer="A-SENTINEL")], ["F-SENTINEL.pdf"]
    )

    assert [message.role for message in messages] == ["system", "user"]
    for sentinel in ["Q-SENTINEL", "H-SENTINEL", "A-SENTINEL", "F-SENTINEL.pdf"]:
        assert sentinel not in messages[0].content
        assert sentinel in messages[1].content


def test_sections_in_order() -> None:
    content = build_messages("Q", [], ["a.pdf"])[1].content

    assert content.index("<documents>") < content.index("<history>") < content.index("<question>")


def test_history_answers_lose_citations_and_are_capped() -> None:
    answer = "Atlas cost 5M [1][2]. " + "x" * 2000

    content = build_messages("Q", [HistoryTurn(question="H", answer=answer)], ["a.pdf"])[1].content

    assert "Atlas cost 5M" in content
    assert "[1]" not in content
    assert "[2]" not in content
    assert content.count("x") <= 1000


def test_empty_history_reads_none() -> None:
    content = build_messages("Q", [], ["a.pdf"])[1].content

    history_section = content[content.index("<history>") : content.index("</history>")]
    assert "(none)" in history_section
