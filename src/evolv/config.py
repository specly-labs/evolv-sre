"""Typed configuration. Nothing here imports heavy optional deps."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def home() -> Path:
    """Root of all agent state. Overridable for tests via EVOLV_HOME."""
    return Path(os.environ.get("EVOLV_HOME", Path.home())) / ".evolv"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EVOLV_", extra="ignore")

    home: Path = Field(default_factory=home)
    model: str = "gpt-6-luna"
    base_url: str | None = None

    @property
    def local_endpoint(self) -> bool:
        """A model served on this machine: free, so a cap is about time, not money."""
        return is_local(self.base_url or "")

    api_key_env: str = "OPENAI_API_KEY"
    # None leaves the provider's default: some models reject temperature=0 outright.
    temperature: float | None = None
    # budgets (defaults; policy may override per cluster)
    max_steps: int = 12
    max_tool_calls: int = 40
    max_tokens: int = 150_000
    wall_clock_s: int = 600
    max_script_repairs: int = 2
    max_evidence_excerpt: int = 2_000
    max_tool_output_per_turn: int = 24_000
    # The model must be told how much it may write back, or the completion is
    # unbounded and no cost cap can be enforced before the call.
    max_output_tokens: int = 4096
    # How many times the client retries a failed call. Each retry is a real request
    # that costs real input tokens, so the number is explicit and the transport
    # checks the cap before every one of them.
    max_retries: int = 4
    # The fallback effort; graph/limits.py sets one per kind of call.
    reasoning_effort: str = "medium"
    # Characters-per-token of 4 undercounts JSON and non-English text, so the
    # pre-call estimate is scaled before it is priced.
    token_safety_factor: float = 1.3
    checkpoint_retention_days: int = 30
    sandbox_wall_clock_s: int = 15
    sandbox_memory_mb: int = 256
    sandbox_cpu_s: int = 10

    @property
    def policy_file(self) -> Path:
        return self.home / "policy.yaml"

    @property
    def checkpoints_db(self) -> Path:
        return self.home / "checkpoints.db"

    @property
    def audit_log(self) -> Path:
        return self.home / "audit.jsonl"

    @property
    def runbooks_db(self) -> Path:
        return self.home / "runbooks.db"

    @property
    def tools_dir(self) -> Path:
        return self.home / "tools"

    @property
    def clusters_dir(self) -> Path:
        return self.home / "clusters"

    def ensure_dirs(self) -> None:
        for p in (self.home, self.tools_dir, self.clusters_dir):
            p.mkdir(parents=True, exist_ok=True, mode=0o700)


@lru_cache(maxsize=1)
def settings() -> Settings:
    return Settings()


def load_env_file(path: str | Path | None = None) -> bool:
    """Populate os.environ from a local `.env`, if one is present.

    The credential is read from the environment by name (`api_key_env`), and pydantic's
    own `env_file` only fills fields — it never touches os.environ. So a `.env` that is
    not loaded here looks set and is not, which is the worst of both states.

    `override=False`: a value already exported by the shell or CI always wins, so a stray
    file cannot silently redirect a run to another endpoint or key.
    """
    from dotenv import load_dotenv

    return bool(load_dotenv(dotenv_path=path, override=False))


# Loaded once at import: `.env` is a local convenience, and the environment still wins.
load_env_file()


def reset_settings() -> None:
    settings.cache_clear()


def is_local(url: str) -> bool:
    """One definition of a local endpoint, shared by the llm, the meter and the plan."""
    from urllib.parse import urlparse

    host = urlparse(url).hostname or ""
    return host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local")
