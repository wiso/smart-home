from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

# Normalized states, the same for every provider
RUNNING = "running"
STOPPED = "stopped"
STARTING = "starting"
STOPPING = "stopping"
MISSING = "missing"      # instance not found (destroyed, wrong id/label)
UNKNOWN = "unknown"


@dataclass
class InstanceInfo:
    id: str
    state: str
    ssh_host: str | None = None
    ssh_port: int | None = None
    gpu_name: str | None = None
    num_gpus: int | None = None
    cost_per_hour: float = 0.0       # $/h while running
    storage_cost_per_hour: float = 0.0  # $/h even when stopped
    status_msg: str | None = None
    label: str | None = None
    image: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GPUProvider(ABC):
    """Minimal interface a provider must implement.

    To add a provider: subclass it in providers/<name>.py and
    register it in providers/__init__.py.
    """

    name: str = "base"
    can_start_stop: bool = True

    @abstractmethod
    async def resolve(self, instance_id: str | None, label: str | None) -> InstanceInfo:
        """Find the instance (by id or label) and return its state."""

    @abstractmethod
    async def start(self, instance_id: str) -> None: ...

    @abstractmethod
    async def stop(self, instance_id: str) -> None: ...

    async def close(self) -> None:
        return None
