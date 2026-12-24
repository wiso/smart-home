from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import Any

import httpx

from providers import InstanceInfo, make_provider
from providers.base import MISSING, RUNNING, STARTING, STOPPED, STOPPING
from settings import Settings, load_settings
from tunnel import SSHTunnel

log = logging.getLogger("gpu.manager")


class Unavailable(Exception):
    """Il modello non puo' essere servito ora (autostart off, budget, istanza mancante)."""


class GPUManager:
    def __init__(self, settings: Settings | None = None) -> None:
        self.events: deque[dict[str, Any]] = deque(maxlen=50)
        self.lock = asyncio.Lock()          # serializza avvio/arresto
        self.http = httpx.AsyncClient(timeout=5.0)
        self.instance: InstanceInfo | None = None
        self.last_poll = 0.0
        self.poll_error: str | None = None
        self.last_error: str | None = None
        self.op: str | None = None          # "starting" / "stopping" mentre e' in corso un'operazione
        self.model_ready = False
        self.model_ids: list[str] = []
        self.hermes_up: bool | None = None
        self.active_requests = 0
        self.last_activity = time.time()
        self.running_since: float | None = None
        self._last_tick = time.time()
        self._configure(settings or load_settings())
        self._load_state()

    # ---- configurazione / stato persistente ------------------------------

    def _configure(self, s: Settings) -> None:
        self.s = s
        self.provider = make_provider(s.provider_type, s.provider_options)
        self.tunnel = SSHTunnel(s.tunnel_host, s.tunnel_port, s.remote_port, s.ssh_user,
                                s.ssh_key_file, s.known_hosts_dir)

    async def reload(self) -> None:
        async with self.lock:
            await self.tunnel.stop()
            await self.provider.close()
            self._configure(load_settings())
            self.instance, self.model_ready, self.last_poll = None, False, 0.0
            self.event("info", f"configurazione ricaricata (provider {self.s.provider_type})")
        await self.refresh(force=True)

    def _load_state(self) -> None:
        try:
            st = json.loads(self.s.state_file.read_text())
        except (OSError, ValueError):
            st = {}
        self.autostart: bool = st.get("autostart", True)
        self.hold_until: float = st.get("hold_until", 0.0)
        self.daily: dict[str, dict[str, float]] = st.get("daily", {})
        self.requests_total: int = st.get("requests_total", 0)
        self.requests_failed: int = st.get("requests_failed", 0)
        self.starts_total: int = st.get("starts_total", 0)

    def save_state(self) -> None:
        keep = sorted(self.daily)[-62:]
        st = {
            "autostart": self.autostart, "hold_until": self.hold_until,
            "daily": {k: self.daily[k] for k in keep},
            "requests_total": self.requests_total, "requests_failed": self.requests_failed,
            "starts_total": self.starts_total,
        }
        tmp = self.s.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=1))
        tmp.replace(self.s.state_file)

    def event(self, level: str, msg: str) -> None:
        getattr(log, "warning" if level == "warn" else level, log.info)(msg)
        self.events.appendleft({"ts": datetime.now().isoformat(timespec="seconds"), "level": level, "msg": msg})

    # ---- stato ------------------------------------------------------------

    @property
    def phase(self) -> str:
        if self.op:
            return self.op
        inst = self.instance
        if inst is None:
            return "error" if self.poll_error else "unknown"
        if inst.state == RUNNING:
            if self.model_ready:
                return "ready"
            return "loading_model" if self.tunnel.running else "running"
        if inst.state == STOPPED and self.last_error:
            return "error"
        return inst.state

    @property
    def today(self) -> dict[str, float]:
        return self.daily.setdefault(date.today().isoformat(), {"compute": 0.0, "storage": 0.0, "seconds": 0.0})

    def hold_active(self) -> bool:
        return self.hold_until > time.time()

    def idle_remaining(self) -> int | None:
        if self.instance is None or self.instance.state != RUNNING:
            return None
        if self.active_requests or self.hold_active():
            return self.s.idle_seconds
        return max(0, int(self.s.idle_seconds - (time.time() - self.last_activity)))

    def budget_exceeded(self) -> bool:
        return bool(self.s.max_daily_cost) and self.today["compute"] >= self.s.max_daily_cost

    def status(self) -> dict[str, Any]:
        inst = self.instance
        now = time.time()
        session_h = (now - self.running_since) / 3600 if self.running_since else 0.0
        month = date.today().strftime("%Y-%m")
        month_cost = sum(v["compute"] + v["storage"] for k, v in self.daily.items() if k.startswith(month))
        return {
            "phase": self.phase,
            "ready": self.phase == "ready",
            "provider": self.s.provider_type,
            "can_start_stop": self.provider.can_start_stop,
            "instance": inst.to_dict() if inst else None,
            "instance_id": inst.id if inst else None,
            "instance_state": inst.state if inst else None,
            "gpu_name": inst.gpu_name if inst else None,
            "gpu_util": (inst.extra.get("gpu_util") if inst else None),
            "gpu_temp": (round(inst.extra["gpu_temp"], 1) if inst and inst.extra.get("gpu_temp") is not None else None),
            "status_msg": inst.status_msg if inst else None,
            "storage_cost_per_hour": inst.storage_cost_per_hour if inst else 0.0,
            "model": self.s.model_name,
            "model_loaded": self.model_ids,
            "tunnel": {"up": self.tunnel.running,
                       "target": f"{self.tunnel.target[0]}:{self.tunnel.target[1]}" if self.tunnel.target else None,
                       "local": f"{self.s.tunnel_host}:{self.s.tunnel_port}",
                       "log": list(self.tunnel.stderr_tail)[-5:]},
            "autostart": self.autostart,
            "hold_until": datetime.fromtimestamp(self.hold_until).isoformat(timespec="seconds") if self.hold_active() else None,
            "active_requests": self.active_requests,
            "idle_seconds": int(now - self.last_activity),
            "idle_remaining": self.idle_remaining(),
            "idle_timeout": self.s.idle_seconds,
            "session_hours": round(session_h, 3),
            "session_cost": round(session_h * (inst.cost_per_hour if inst else 0), 4),
            "cost_per_hour": inst.cost_per_hour if inst else 0.0,
            "cost_today": round(self.today["compute"] + self.today["storage"], 4),
            "compute_cost_today": round(self.today["compute"], 4),
            "gpu_hours_today": round(self.today["seconds"] / 3600, 3),
            "cost_month": round(month_cost, 3),
            "max_daily_cost": self.s.max_daily_cost,
            "budget_exceeded": self.budget_exceeded(),
            "requests_total": self.requests_total,
            "requests_failed": self.requests_failed,
            "starts_total": self.starts_total,
            "hermes_up": self.hermes_up,
            "last_error": self.last_error,
            "poll_error": self.poll_error,
            "last_poll": datetime.fromtimestamp(self.last_poll).isoformat(timespec="seconds") if self.last_poll else None,
            "events": list(self.events)[:20],
        }

    # ---- interazione col fornitore ---------------------------------------

    async def refresh(self, force: bool = False) -> InstanceInfo | None:
        interval = self.s.poll_seconds
        if self.instance and self.instance.state in (STARTING, STOPPING):
            interval = 10
        if not force and time.time() - self.last_poll < interval:
            return self.instance
        try:
            info = await self.provider.resolve(self.s.instance_id, self.s.instance_label)
            self.poll_error = None
        except Exception as exc:  # rete / API giu': tieni l'ultimo stato noto
            self.poll_error = f"{type(exc).__name__}: {exc}"
            log.warning("poll fallito: %s", self.poll_error)
            return self.instance
        prev = self.instance
        self.last_poll = time.time()
        self.instance = info
        if prev is None or prev.state != info.state or prev.id != info.id:
            self._on_transition(prev, info)
        return info

    def _on_transition(self, prev: InstanceInfo | None, info: InstanceInfo) -> None:
        if prev is not None and prev.id != info.id and info.state != MISSING:
            self.event("info", f"nuova istanza {info.id} ({info.gpu_name})")
        if info.state == RUNNING:
            if self.running_since is None:
                self.running_since = time.time()
                # accesa da fuori (sito del fornitore): il timer di inattivita' parte da ora
                self.last_activity = max(self.last_activity, time.time())
            if prev is not None:
                self.event("info", f"istanza {info.id} accesa ({info.gpu_name}, ${info.cost_per_hour:.3f}/h)")
        else:
            if self.running_since is not None:
                self.event("info", f"istanza {info.id} {info.state}")
            self.running_since = None
            self.model_ready = False
        if info.state == MISSING:
            self.event("error", f"istanza non trovata (id={self.s.instance_id}, label={self.s.instance_label})")

    async def ensure_ready(self, reason: str) -> None:
        if self.phase == "ready" and self.tunnel.running:
            return
        async with self.lock:
            try:
                await self._ensure_ready_locked(reason)
                self.last_error = None
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.event("error", f"avvio fallito: {self.last_error}")
                raise
            finally:
                self.op = None

    async def _ensure_ready_locked(self, reason: str) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.s.startup_seconds
        info = await self.refresh(force=True)
        if info is None:
            raise Unavailable(f"fornitore non raggiungibile: {self.poll_error}")
        if info.state == MISSING:
            raise Unavailable("istanza non trovata: controlla instance.id / instance.label")

        if info.state != RUNNING:
            if not self.provider.can_start_stop:
                raise Unavailable(f"istanza {info.state} e il provider non la puo' accendere")
            if self.budget_exceeded():
                raise Unavailable("budget giornaliero superato")
            self.op = "starting"
            if info.state in (STOPPED, STOPPING) or info.extra.get("intended_status") != "running":
                self.event("info", f"accensione istanza {info.id} ({reason})")
                await self.provider.start(info.id)
                self.starts_total += 1
                self.save_state()
            while info is None or info.state != RUNNING:
                if loop.time() > deadline:
                    raise TimeoutError(f"istanza non accesa in tempo ({info.status_msg if info else '?'})")
                await asyncio.sleep(5)
                info = await self.refresh(force=True)

        if not info.ssh_host or not info.ssh_port:
            raise RuntimeError("l'istanza non espone un endpoint SSH")
        target = (info.ssh_host, info.ssh_port)
        if not self.tunnel.running or self.tunnel.target != target:
            self.op = "connecting"
            # sshd puo' non essere ancora pronto subito dopo l'accensione
            while True:
                try:
                    await self.tunnel.start(*target, instance_key=f"{self.s.provider_type}-{info.id}")
                    self.event("info", f"tunnel attivo verso {target[0]}:{target[1]}")
                    break
                except (RuntimeError, TimeoutError) as exc:
                    if loop.time() > deadline:
                        raise
                    log.info("tunnel non ancora pronto: %s", exc)
                    await asyncio.sleep(5)

        self.op = "loading_model"
        while not await self.check_model():
            if loop.time() > deadline:
                raise TimeoutError("il modello non e' diventato pronto in tempo")
            if not self.tunnel.running:
                await self.tunnel.start(*target, instance_key=f"{self.s.provider_type}-{info.id}")
            await asyncio.sleep(3)
        self.event("info", f"modello pronto: {', '.join(self.model_ids) or self.s.model_name}")
        self.last_activity = time.time()

    async def check_model(self) -> bool:
        try:
            r = await self.http.get(f"{self.s.model_base_url}/models")
            if r.status_code == 200:
                self.model_ids = [m.get("id") for m in r.json().get("data", [])]
                self.model_ready = True
                return True
        except (httpx.HTTPError, ValueError):
            pass
        self.model_ready = False
        return False

    async def stop(self, reason: str) -> None:
        async with self.lock:
            self.op = "stopping"
            try:
                await self.tunnel.stop()
                self.model_ready = False
                info = await self.refresh(force=True)
                if self.provider.can_start_stop and info and info.state in (RUNNING, STARTING):
                    self.event("info", f"spegnimento istanza {info.id} ({reason})")
                    await self.provider.stop(info.id)
                await self.refresh(force=True)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.event("error", f"spegnimento fallito: {self.last_error}")
                raise
            finally:
                self.op = None

    # ---- richieste --------------------------------------------------------

    @asynccontextmanager
    async def request(self):
        self.active_requests += 1
        self.last_activity = time.time()
        try:
            if self.phase != "ready":
                if not self.autostart:
                    raise Unavailable("avvio automatico disattivato")
                await self.ensure_ready("richiesta")
            self.requests_total += 1
            yield
        except BaseException:
            self.requests_failed += 1
            raise
        finally:
            self.active_requests -= 1
            self.last_activity = time.time()

    # ---- ciclo di controllo -------------------------------------------------

    async def tick(self) -> None:
        now = time.time()
        dt, self._last_tick = now - self._last_tick, now
        info = await self.refresh()

        if info is not None:
            day = self.today
            day["storage"] += info.storage_cost_per_hour * dt / 3600
            if info.state in (RUNNING, STARTING, STOPPING):
                day["compute"] += info.cost_per_hour * dt / 3600
                day["seconds"] += dt

        if self.lock.locked() or info is None or info.state != RUNNING:
            return

        # salute di modello e tunnel quando l'istanza e' accesa
        if self.tunnel.running:
            was_ready = self.model_ready
            if not await self.check_model() and was_ready:
                self.event("warn", "il modello non risponde")
        elif self.model_ready:
            self.model_ready = False
            self.event("warn", "tunnel caduto, verra' riaperto alla prossima richiesta")

        if not self.provider.can_start_stop:
            return
        if self.budget_exceeded():
            self.autostart = False
            self.save_state()
            self.event("warn", f"budget giornaliero ${self.s.max_daily_cost} superato: spengo e disattivo l'avvio automatico")
            await self.stop("budget")
            return
        session_h = (now - self.running_since) / 3600 if self.running_since else 0
        if self.s.max_session_hours and session_h >= self.s.max_session_hours and not self.active_requests:
            self.hold_until = 0
            self.save_state()
            self.event("warn", f"accesa da {session_h:.1f} h: spegnimento di sicurezza")
            await self.stop("durata massima")
            return
        if self.idle_remaining() == 0:
            await self.stop(f"inattiva da {self.s.idle_seconds // 60} min")

    async def check_hermes(self) -> None:
        if not self.s.hermes_url:
            return
        try:
            r = await self.http.get(self.s.hermes_url)
            self.hermes_up = r.status_code < 500
        except httpx.HTTPError:
            self.hermes_up = False

    async def run(self) -> None:
        n = 0
        while True:
            try:
                await self.tick()
                if n % 6 == 0:
                    await self.check_hermes()
                    self.save_state()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("errore nel ciclo di controllo")
            n += 1
            await asyncio.sleep(5)

    # ---- comandi manuali ----------------------------------------------------

    def set_hold(self, minutes: float) -> None:
        self.hold_until = time.time() + minutes * 60 if minutes > 0 else 0.0
        self.last_activity = time.time()
        self.save_state()
        self.event("info", f"tieni accesa per {minutes:.0f} min" if minutes > 0 else "hold annullato")

    def set_autostart(self, enabled: bool) -> None:
        self.autostart = enabled
        self.save_state()
        self.event("info", f"avvio automatico {'attivato' if enabled else 'disattivato'}")

    async def close(self) -> None:
        self.save_state()
        await self.tunnel.stop()
        await self.provider.close()
        await self.http.aclose()
