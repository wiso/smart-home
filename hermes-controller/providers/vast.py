from __future__ import annotations

import os

import httpx

from .base import (
    MISSING,
    RUNNING,
    STARTING,
    STOPPED,
    STOPPING,
    UNKNOWN,
    GPUProvider,
    InstanceInfo,
)

API_V0 = "https://console.vast.ai/api/v0"
API_V1 = "https://console.vast.ai/api/v1"


def _load_api_key(path: str | None) -> str:
    if os.environ.get("VAST_API_KEY"):
        return os.environ["VAST_API_KEY"]
    if path:
        with open(os.path.expanduser(path), encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VAST_API_KEY="):
                    return line.partition("=")[2].strip().strip("'\"")
    raise RuntimeError("VAST_API_KEY non trovata (env o api_key_file)")


class VastProvider(GPUProvider):
    name = "vast"

    def __init__(self, api_key_file: str | None = None, **_: object) -> None:
        key = _load_api_key(api_key_file)
        self.client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {key}"}, timeout=20.0
        )

    async def _list(self) -> list[dict]:
        r = await self.client.get(f"{API_V1}/instances/")
        r.raise_for_status()
        return r.json().get("instances", [])

    async def _get(self, instance_id: str) -> dict | None:
        r = await self.client.get(f"{API_V0}/instances/{instance_id}/")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        data = r.json().get("instances", r.json())
        return data or None

    async def resolve(self, instance_id: str | None, label: str | None) -> InstanceInfo:
        raw: dict | None = None
        if instance_id:
            raw = await self._get(instance_id)
        elif label:
            matches = [i for i in await self._list() if i.get("label") == label]
            # piu' istanze con la stessa label: preferisci quella accesa, poi la piu' recente
            matches.sort(key=lambda i: (i.get("actual_status") == "running", i.get("id", 0)), reverse=True)
            if matches:
                raw = await self._get(str(matches[0]["id"])) or matches[0]
        if not raw:
            return InstanceInfo(id=instance_id or "", state=MISSING, label=label)
        return self._to_info(raw)

    @staticmethod
    def _state(raw: dict) -> str:
        actual = raw.get("actual_status")
        intended = raw.get("intended_status") or raw.get("cur_state")
        if actual == "running":
            return STOPPING if intended == "stopped" else RUNNING
        if actual in ("exited", "stopped", "offline", None) and intended == "stopped":
            return STOPPED
        if intended == "running":
            return STARTING  # loading / scheduling / created
        if actual in ("exited", "stopped"):
            return STOPPED
        return UNKNOWN

    def _to_info(self, raw: dict) -> InstanceInfo:
        # SSH diretto (IP pubblico + porta mappata) se disponibile, altrimenti il proxy vast
        host, port = raw.get("ssh_host"), raw.get("ssh_port")
        mapped = (raw.get("ports") or {}).get("22/tcp")
        if raw.get("public_ipaddr") and mapped:
            host, port = raw["public_ipaddr"].strip(), int(mapped[0]["HostPort"])
        storage = float(raw.get("storage_total_cost") or 0)
        if not storage:
            storage = float(raw.get("storage_cost") or 0) * float(raw.get("disk_space") or 0) / (30 * 24)
        return InstanceInfo(
            id=str(raw.get("id")),
            state=self._state(raw),
            ssh_host=host,
            ssh_port=int(port) if port else None,
            gpu_name=raw.get("gpu_name"),
            num_gpus=raw.get("num_gpus"),
            cost_per_hour=float(raw.get("dph_total") or 0),
            storage_cost_per_hour=round(storage, 5),
            status_msg=(raw.get("status_msg") or "").strip() or None,
            label=raw.get("label"),
            image=raw.get("image_uuid"),
            extra={
                "actual_status": raw.get("actual_status"),
                "intended_status": raw.get("intended_status"),
                "gpu_util": raw.get("gpu_util"),
                "gpu_temp": raw.get("gpu_temp"),
                "gpu_ram_mb": raw.get("gpu_totalram"),
                "disk_usage_gb": raw.get("disk_usage"),
                "disk_space_gb": raw.get("disk_space"),
                "reliability": raw.get("reliability2"),
                "geolocation": raw.get("geolocation"),
                "machine_id": raw.get("machine_id"),
            },
        )

    async def _set_state(self, instance_id: str, state: str) -> None:
        r = await self.client.put(f"{API_V0}/instances/{instance_id}/", json={"state": state})
        r.raise_for_status()
        body = r.json()
        if isinstance(body, dict) and body.get("success") is False:
            raise RuntimeError(f"vast: {body.get('msg') or body.get('error')}")

    async def start(self, instance_id: str) -> None:
        await self._set_state(instance_id, "running")

    async def stop(self, instance_id: str) -> None:
        await self._set_state(instance_id, "stopped")

    async def close(self) -> None:
        await self.client.aclose()
