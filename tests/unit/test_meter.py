"""UX-0: one meter, sequential evidence ids, and counters that match the audit."""

from evolv.graph.evidence import evidence_ref
from evolv.graph.meter import Meter


class _Resp:
    def __init__(self, content: str, usage: dict | None = None) -> None:
        self.content = content
        if usage is not None:
            self.usage_metadata = usage


def test_evidence_ids_are_sequential_and_keep_a_content_hash():
    ledger: list[dict] = []
    ids = []
    for payload in ({"a": 1}, {"a": 1}, {"b": 2}):
        short, sha = evidence_ref(ledger, "tool", payload)
        ledger.append({"id": short, "sha": sha})
        ids.append(short)
    assert ids == ["E1", "E2", "E3"], "ids follow production order"
    assert ledger[0]["sha"] == ledger[1]["sha"], "the same observation hashes the same"
    assert ledger[0]["sha"] != ledger[2]["sha"]


def test_provider_usage_is_preferred_over_the_estimate():
    m = Meter(run_id="r")
    m.llm(["a" * 400], _Resp("b" * 400, {"input_tokens": 12, "output_tokens": 7}))
    assert (m.prompt_tokens, m.completion_tokens) == (12, 7)
    assert m.tokens_estimated is False


def test_without_usage_the_count_is_marked_estimated():
    m = Meter(run_id="r")
    m.llm(["a" * 400], _Resp("b" * 40))
    assert m.tokens == 110 and m.tokens_estimated is True


def test_the_status_line_is_one_row_of_what_happened():
    m = Meter(
        run_id="r", limits={"steps_limit": 12, "tool_calls_limit": 40, "tokens_limit": 150_000}
    )
    m.step("intake")
    m.tool("pods_list")
    m.sandbox("script", 0)
    m.llm(["x" * 400], _Resp("y" * 400))
    line = m.status_line(elapsed_s=69, token_ttl_s=52 * 60)
    assert line.startswith("steps 1/12 \u00b7 calls 2/40 \u00b7 tokens ~200/150.0k \u00b7 time 69s")
    assert line.endswith("token ttl 52m")
    assert "\n" not in line


def test_one_tool_call_is_one_metered_tool_call():
    m = Meter(run_id="r")
    m.tool("pods_list")
    m.sandbox("list_network_policies", 0)
    assert (m.tool_calls, m.sandbox_runs) == (2, 1), "sandbox execution is included in calls"
    kinds = [e["kind"] for e in m.events]
    assert kinds == ["tool", "sandbox"], "the meter records tools and sandbox runs"
