from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

# Stati normalizzati, uguali per ogni fornitore
RUNNING = "running"
STOPPED = "stopped"
STARTING = "starting"
STOPPING = "stopping"
MISSING = "missing"      # istanza non trovata (distrutta, id/label sbagliati)
UNKNOWN = "unknown"


@dataclass
class InstanceInfo:
    id: str
    state: str
    ssh_host: str | None = None
    ssh_port: int | None = None
    gpu_name: str | None = None
    num_gpus: int | None = None
    cost_per_hour: float = 0.0       # $/h mentre e' accesa
    storage_cost_per_hour: float = 0.0  # $/h anche da spenta
    status_msg: str | None = None
    label: str | None = None
    image: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GPUProvider(ABC):
    """Interfaccia minima che un fornitore deve implementare.

    Per aggiungere un fornitore: sottoclasse in providers/<nome>.py e
    registrarla in providers/__init__.py.
    """

    name: str = "base"
    can_start_stop: bool = True

    @abstractmethod
    async def resolve(self, instance_id: str | None, label: str | None) -> InstanceInfo:
        """Trova l'istanza (per id o per label) e ne restituisce lo stato."""

    @abstractmethod
    async def start(self, instance_id: str) -> None: ...

    @abstractmethod
    async def stop(self, instance_id: str) -> None: ...

    async def close(self) -> None:
        return None
