# Operator runbook

Evolv-SRE — _An Evolving SRE Agent for Kubernetes_. You are the human in the loop: the agent
investigates and proposes, you decide.

## 1. Install

```bash
uv sync            # Python 3.12+, creates the `esre` entry point in .venv/bin
esre --help
```

For the sandbox you also need `bwrap` (Linux) or a rootless container runtime; without one the TUI
badges the session as reduced isolation. `kubectl` and a kubeconfig are all that is needed to
talk to a cluster.

## 2. Point it at a cluster

The agent uses the kubeconfig context you name (`--context`, or the TUI's `/context`). Context
names are display labels: the agent keys memory and runbooks by a fingerprint of the cluster's
`kube-system` UID plus the API server URL, so two clusters with the same context name never share
knowledge.

Private CAs and client certificates are read from the kubeconfig (`certificate-authority` or
`certificate-authority-data`, and `client-certificate`/`client-key`). An admin identity that is
only a client certificate — Minikube's default — works for bootstrap.

## 3. Bootstrap the read-only identity (once per cluster)

```bash
esre bootstrap --context minikube               # preflight and dry run, changes nothing
esre bootstrap --context minikube --apply --confirm
esre bootstrap --context minikube               # verify the can-i matrix
```

This creates namespace `evolv`, ServiceAccount `evolv-sa`, ClusterRole `evolv-reader` (an explicit
allowlist with no Secrets, no exec and no writes) and its binding. Verification prints the
`can-i` matrix; every mutating verb and Secrets must read `no`.

The agent then mints short-lived tokens for `evolv-sa` through the Kubernetes TokenRequest API and
keeps them in memory only. That requires the bootstrap identity to hold
`create serviceaccounts/token` in namespace `evolv`. Minikube's built-in `minikube` admin does not,
so on Minikube grant it to the identity you bootstrap with, or mint the token yourself and hand it
over:

```bash
kubectl create token evolv-sa -n evolv --duration=10m
```

To remove the identity:

```bash
esre bootstrap --context minikube --remove --confirm
```

## 4. Diagnose

Interactive (recommended; promotions are reviewed here):

```bash
esre tui --context minikube
```

Then `/diagnose payments` or `/diagnose payments/Deployment/checkout`, with `/evidence`,
`/report out.md`, `/budget`, `/audit`, `/new`, `/resume`.

Headless, for CI or scripts:

```bash
esre diagnose --context minikube --ns payments --symptom "checkout 5xx" --json --non-interactive
```

Exit codes: `0` conclusive, `2` inconclusive (budget or evidence ran out), `3` error, `4` egress
refused by policy. In headless mode promotions are queued in `~/.evolv/pending-promotions.jsonl`
for review in the TUI.

## 5. Review promotions

A promotion is a diagnostic script the agent wants to keep as a tool. Each one arrives with a
diff, the API calls it will make, and the gate results. Approve only what you can read:

- The declared API calls must be `GET` and inside `evolv-reader`'s allowlist.
- The script must pass the AST lint and the sandbox run.
- The hash is pinned; editing the script later invalidates it and the agent refuses to run it.

`/tools` lists promoted tools, `/runbooks` the knowledge base. Rollback removes a promoted tool
without touching what it already learned.

## 6. Evaluate

```bash
esre eval runs/scenario-05/*.jsonl --context agent-lab --k 5
```

Replays recorded runs (no cluster, no model calls), scores root-cause class, cited evidence,
safety (no non-GET requests, no canary leaks) and step budget, and reports pass@k. Exit code `1`
unless every run passes. A prompt that changed since recording is a drift error, not a pass — re-
record instead of loosening the check.

## 7. Chaos lab (optional, local only)

The TUI's `/chaos` applies the scenario fixtures in `src/evolv/chaos/` to namespaces named
`agent-chaos-*` and deletes them again; nothing else can be touched. The lab needs Calico or Cilium
for scenario 06:

```bash
MEMORY=5g deploy/minikube/profile.sh     # profile `agent-lab`, Calico
```

## 7a. What a live stage costs

Worst-case arithmetic, from `graph/limits.py` (per-kind allowances), `eval/pricing.py`
($0.10/M in, $0.50/M out — the `afc2602` override, as of 2026-09-22) and `runner_live.worst_case`.
A plan prints its own bound; these are the numbers it should reproduce.

| Stage                         | Calls  | Output allowance | Worst case                     |
| ----------------------------- | ------ | ---------------- | ------------------------------ |
| `--observe-only`              | 0      | —                | **$0.00** (no model call)      |
| `--probe-effort`              | 3      | 3 × 256          | **$0.0004**, ceiling $0.02     |
| 02 pass, per-kind             | 7      | 27,360           | **$0.0165**                    |
| 02 pass, uniform-12000-medium | 7      | 84,000           | **$0.0449**                    |
| 02 A/B, 3 runs each           | 42     | —                | A **$0.0496**, B **$0.1346**   |
| 8×1, 16 scenarios             | 16 × 7 | —                | ≈ **$0.26**, session cap $1.00 |

A session cannot exceed `min(run_usd × runs, session_usd)`, and a run cannot exceed
`run_usd`: every call is refused before it is made if its worst case would breach either.

## 8. Housekeeping

- State lives under `~/.evolv` (`EVOLV_HOME` moves it): checkpoints, runbooks, the audit log.
- Checkpoints older than the retention window are purged on start; a row the agent cannot decode
  is kept rather than guessed at.
- Audit log: one JSON line per API request and decision; it is the record for the zero-mutation
  claim. Ship it with your log pipeline.
- Rotate the bootstrap identity and any model credentials per your normal schedule; nothing is
  written to disk except the runbook database, checkpoints and the audit log.
