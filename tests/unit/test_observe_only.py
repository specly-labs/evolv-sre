"""`esre live --observe-only` watches a scenario and spends nothing."""

from __future__ import annotations

from evolv.eval import observe_only


def test_the_window_and_cadence_are_what_the_help_says():
    assert observe_only.OBSERVE_TIMEOUT_S == 300.0
    assert observe_only.OBSERVE_INTERVAL_S == 10.0


def test_a_line_names_every_fact_the_operator_asked_for():
    rows = [
        {
            "name": "web-0",
            "phase": "Running",
            "ready": 0,
            "containers": 1,
            "restarts": 2,
            "waiting": "CrashLoopBackOff",
            "conditions": ["Ready=False", "ContainersReady=False"],
        }
    ]
    text = observe_only.line(10.0, rows)
    for fact in ("web-0", "phase=Running", "ready=0/1", "restarts=2", "CrashLoopBackOff"):
        assert fact in text
    assert "Ready=False" in text


def test_no_pods_is_said_explicitly_not_left_blank():
    assert "no pods" in observe_only.line(0.0, [])


def test_watch_polls_until_the_window_closes_and_returns_the_last_read(monkeypatch):
    reads = []

    def fake_pods(context, namespace):
        reads.append((context, namespace))
        return [{"name": f"p{len(reads)}", "phase": "Running"}]

    now = [0.0]
    printed = []
    monkeypatch.setattr(observe_only, "pods", fake_pods)

    def tick() -> float:
        return now[0]

    def advance(_s: float) -> None:
        now[0] += 10.0

    last = observe_only.watch(
        "ctx", "ns", emit=printed.append, sleep=advance, clock=tick, timeout_s=20.0
    )
    assert len(reads) == 3, "0s, 10s and 20s"
    assert len(printed) == 3
    assert last[0]["name"] == "p3"


def test_observe_applies_the_namespace_with_the_run_label_and_always_cleans_up(monkeypatch):
    from evolv.eval import cleanup as cleanup_mod

    applied, cleaned = [], []

    monkeypatch.setattr(
        "evolv.eval.wire.apply", lambda context, manifests: applied.append((context, manifests))
    )
    monkeypatch.setattr(observe_only, "watch", lambda *_a, **_k: [])
    monkeypatch.setattr(
        cleanup_mod, "cleanup", lambda context, run_id=None, **_k: cleaned.append(run_id)
    )
    observe_only.observe("ctx", "agent-chaos-08-obs1", "run-1", [{"kind": "Pod"}])

    manifests = applied[0][1]
    assert manifests[0]["metadata"]["labels"][cleanup_mod.LABEL] == "run-1"
    assert manifests[-1] == {"kind": "Pod"}
    assert cleaned == ["run-1"]


def test_a_failed_watch_still_cleans_up(monkeypatch):
    from evolv.eval import cleanup as cleanup_mod

    cleaned = []
    monkeypatch.setattr("evolv.eval.wire.apply", lambda *_a: None)
    monkeypatch.setattr(
        cleanup_mod, "cleanup", lambda context, run_id=None, **_k: cleaned.append(run_id)
    )

    def boom(*_a, **_k):
        raise RuntimeError("cluster went away")

    monkeypatch.setattr(observe_only, "watch", boom)
    try:
        observe_only.observe("ctx", "ns", "run-2", [])
    except RuntimeError:
        pass
    assert cleaned == ["run-2"]
