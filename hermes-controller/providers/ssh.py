from __future__ import annotations

from .base import RUNNING, GPUProvider, InstanceInfo


class StaticSSHProvider(GPUProvider):
    """Host raggiungibile via SSH senza API di accensione (server proprio,
    fornitore senza API, istanza gestita a mano). Sempre considerato acceso:
    il gateway gestisce solo tunnel e monitoraggio."""

    name = "ssh"
    can_start_stop = False

    def __init__(self, host: str, port: int = 22, gpu_name: str = "", cost_per_hour: float = 0.0, **_: object) -> None:
        self.host, self.port = host, int(port)
        self.gpu_name, self.cost = gpu_name or None, float(cost_per_hour)

    async def resolve(self, instance_id: str | None, label: str | None) -> InstanceInfo:
        return InstanceInfo(
            id=instance_id or self.host, state=RUNNING, ssh_host=self.host, ssh_port=self.port,
            gpu_name=self.gpu_name, cost_per_hour=self.cost, label=label,
        )

    async def start(self, instance_id: str) -> None:
        return None

    async def stop(self, instance_id: str) -> None:
        return None
