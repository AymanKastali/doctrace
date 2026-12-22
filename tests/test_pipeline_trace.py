from doctrace.pipeline_trace import Trace


def test_records_each_step_in_order_with_its_output():
    trace = Trace()

    with trace.step("first") as output:
        output["count"] = 2
    with trace.step("second"):
        pass

    assert [step.name for step in trace.steps] == ["first", "second"]
    assert trace.steps[0].output == {"count": 2}
    assert trace.steps[0].elapsed_ms >= 0
