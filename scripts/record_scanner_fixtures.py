"""Record one scanner fixture per scenario: the snapshot the scanner will classify.

Run against the lab with the chaos namespaces free:

    uv run python scripts/record_scanner_fixtures.py

Each fixture is written to `tests/fixtures/scanner/<id>.json` after two checks, because a
fixture is input the scanner tests trust:

- every path it read is on the broker's allowlist, so a fixture cannot contain a kind the
  agent could never fetch, which would make the tests prove something untrue;
- no canary value appears in it.

The namespace names, uids and timestamps are whatever the cluster produced: the scanner
must not depend on them, and a fixture that hid them would hide a bug that does.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evolv.broker import allowlist
from evolv.chaos import expected
from evolv.eval import fixture_scan
from evolv.eval.cleanup import cleanup, namespace_manifest
from evolv.eval.kubectl import run
from evolv.eval.precondition import NotManifested, wait_for
from evolv.eval.session import _stage
from evolv.eval.wire import apply, observe, server_version
from evolv.graph.triage import triage_snapshot

# Bumped when the fixture format changes, so a recorded snapshot says how it was made.
RECORDER_VERSION = 2
# Bumped when the fixture format changes, so a recorded snapshot says how it was made.
RECORDER_VERSION = 2
# Bumped when the fixture format changes, so a recorded snapshot says how it was made.
RECORDER_VERSION = 2
CONTEXT = "agent-lab"
SERVER_VERSION = "unknown"
SERVER_VERSION = "unknown"
SERVER_VERSION = "unknown"
OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "scanner"
READ_PATHS: list[str] = []


async def fetch(path: str) -> dict:
    """One API read, through the same allowlist the broker enforces.

    A fixture that held a kind the agent could never fetch would make the scanner tests
    prove something untrue, so the path is checked here as well.
    """
    READ_PATHS.append(path)
    allowlist.check(path)
    proc = run(CONTEXT, ["get", "--raw", path])
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or "").strip()[:200])
    return json.loads(proc.stdout or "{}")


async def snapshot_for(ns: str) -> dict:
    READ_PATHS.clear()
    return (await triage_snapshot(fetch, ns)).as_dict(clock=True)


def main() -> int:
    global SERVER_VERSION
    only = {a.upper() for a in sys.argv[1:]}
    sealed = {str(e["id"]).upper() for e in expected() if e.get("sealed")}
    if only & sealed:
        print(f"refusing to record sealed scenario(s): {', '.join(sorted(only & sealed))}")
        return 2
    SERVER_VERSION = server_version(CONTEXT)
    print(f"server {SERVER_VERSION}, recorder v{RECORDER_VERSION}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    # Optional ids on the command line: recording one scenario must not need the rest.
    only = {a.upper() for a in sys.argv[1:]}
    for entry in expected():
        if entry.get("sealed"):
            print(f"skip sealed scenario {entry['id']}", flush=True)
            continue
        if only and str(entry["id"]).upper() not in only:
            continue
        sid = str(entry["id"])
        # Unique per invocation: a fixed name collides with a namespace the previous
        # run is still deleting, and the apply then lands nowhere.
        stamp = int(time.time() * 1000)
        run_id = f"scanner-{sid.lower()}-{stamp}"
        ns = f"agent-chaos-{sid.lower()}-rec{stamp % 100000}"
        manifests = [namespace_manifest(ns, run_id), *_stage(entry, ns, sid)]
        print(f"== {sid} {entry['cls']}", flush=True)
        try:
            apply(CONTEXT, manifests)
            wait_for(
                lambda ns=ns, e=entry: observe(CONTEXT, ns, e),
                entry.get("precondition") or {},
                # Some faults are only visible once they have persisted: a pod has to be
                # past its startup grace before a failing probe is a fault.
                timeout_s=240,
                interval_s=3,
            )
            data = asyncio.run(snapshot_for(ns))
        except NotManifested as exc:
            failures.append(f"{sid}: {exc.detail}")
            continue
        finally:
            cleanup(CONTEXT, run_id=run_id)
        data["server_version"] = SERVER_VERSION
        data["recorder_version"] = RECORDER_VERSION
        text = json.dumps(data, indent=1, sort_keys=True)
        leaks = [c for c in entry.get("canaries") or [] if c in text]
        if leaks:
            failures.append(f"{sid}: canary {leaks[0]} in the snapshot")
            continue
        dirty = fixture_scan.problems(data)
        if dirty:
            failures.append(f"{sid}: {dirty[0]}")
            continue
        (OUT / f"{sid}.json").write_text(text + "\n")
        print(f"   {len(READ_PATHS)} paths, {len(text)} bytes", flush=True)
    if failures:
        print("\nfailures:", *failures, sep="\n  ")
        return 1
    print(f"\nwrote {len(list(OUT.glob('*.json')))} fixtures to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
