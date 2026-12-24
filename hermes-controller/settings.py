from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CONFIG_PATH = Path(os.environ.get("GPU_GATEWAY_CONFIG", Path(__file__).with_name("config.yaml")))


@dataclass
class Settings:
    provider_type: str
    provider_options: dict[str, Any]
    instance_id: str | None
    instance_label: str | None
    ssh_user: str
    ssh_key_file: str | None
    known_hosts_dir: Path
    model_name: str
    remote_port: int
    tunnel_host: str
    tunnel_port: int
    idle_seconds: int
    startup_seconds: int
    poll_seconds: int
    max_daily_cost: float
    max_session_hours: float
    hermes_url: str | None
    state_file: Path
    raw: dict[str, Any] = field(repr=False, default_factory=dict)

    @property
    def model_base_url(self) -> str:
        return f"http://{self.tunnel_host}:{self.tunnel_port}/v1"


def load_settings(path: Path = CONFIG_PATH) -> Settings:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    provider = cfg.get("provider", {})
    ptype = provider.get("type", "vast")
    instance = cfg.get("instance", {})
    ssh = cfg.get("ssh", {})
    model = cfg.get("model", {})
    listen = cfg.get("listen", {})
    timeouts = cfg.get("timeouts", {})
    budget = cfg.get("budget", {})
    checks = cfg.get("checks", {})

    iid = instance.get("id")
    return Settings(
        provider_type=ptype,
        provider_options=provider.get(ptype, {}) or {},
        instance_id=str(iid) if iid not in (None, "") else None,
        instance_label=instance.get("label") or None,
        ssh_user=ssh.get("user", "root"),
        ssh_key_file=ssh.get("key_file"),
        known_hosts_dir=Path(ssh.get("known_hosts_dir", Path(__file__).with_name("known_hosts.d"))),
        model_name=model.get("name", ""),
        remote_port=int(model.get("remote_port", 18000)),
        tunnel_host=listen.get("tunnel_host", "127.0.0.1"),
        tunnel_port=int(listen.get("tunnel_port", 18001)),
        idle_seconds=int(timeouts.get("idle_seconds", 900)),
        startup_seconds=int(timeouts.get("startup_seconds", 900)),
        poll_seconds=int(timeouts.get("poll_seconds", 30)),
        max_daily_cost=float(budget.get("max_daily_cost", 0) or 0),
        max_session_hours=float(budget.get("max_session_hours", 0) or 0),
        hermes_url=checks.get("hermes_url"),
        state_file=Path(cfg.get("state_file", Path(__file__).with_name("state.json"))),
        raw=cfg,
    )
