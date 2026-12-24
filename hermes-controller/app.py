from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from manager import GPUManager, Unavailable

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)


class _QuietPolling(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not any(p in msg for p in ('"GET /status', '"GET /metrics', '"GET /health'))


logging.getLogger("uvicorn.access").addFilter(_QuietPolling())

manager = GPUManager()
client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=None, write=60.0, pool=None))

HOP_BY_HOP = {"host", "connection", "content-length", "transfer-encoding", "keep-alive", "upgrade"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop_task = asyncio.create_task(manager.run())
    yield
    loop_task.cancel()
    try:
        await loop_task
    except asyncio.CancelledError:
        pass
    await client.aclose()
    await manager.close()


app = FastAPI(title="GPU gateway", lifespan=lifespan)


# ---- proxy OpenAI-compatibile ---------------------------------------------

@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def proxy(path: str, request: Request):
    # leggi il corpo PRIMA dell'eventuale accensione (minuti): il client non resta appeso a meta' upload
    body = await request.body()
    ctx = manager.request()
    try:
        await ctx.__aenter__()
    except Unavailable as exc:
        return JSONResponse({"error": {"message": f"GPU non disponibile: {exc}", "type": "unavailable"}},
                            status_code=503, headers={"Retry-After": "60"})
    except Exception as exc:
        return JSONResponse({"error": {"message": f"avvio GPU fallito: {exc}", "type": "startup_failed"}},
                            status_code=502)

    upstream = None
    done = False

    async def finish(exc: BaseException | None = None) -> None:
        nonlocal done
        if done:
            return
        done = True
        if upstream is not None:
            await upstream.aclose()
        await ctx.__aexit__(type(exc) if exc else None, exc, None)

    try:
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP}
        req = client.build_request(request.method, f"{manager.s.model_base_url}/{path}",
                                   params=request.query_params, headers=headers, content=body)
        upstream = await client.send(req, stream=True)

        async def stream():
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await finish()

        resp_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP_BY_HOP}
        return StreamingResponse(stream(), status_code=upstream.status_code, headers=resp_headers)
    except BaseException as exc:
        await finish(exc)
        if isinstance(exc, httpx.HTTPError):
            return JSONResponse({"error": {"message": f"upstream: {exc}", "type": "upstream_error"}}, status_code=502)
        raise


# ---- stato e comandi ---------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/status")
async def status():
    return manager.status()


def _background(coro, what: str):
    task = asyncio.create_task(coro)

    def done(t: asyncio.Task):
        if not t.cancelled() and t.exception():
            logging.getLogger("gpu.app").warning("%s fallito: %s", what, t.exception())

    task.add_done_callback(done)


@app.post("/control/start")
async def control_start(hold_minutes: float = 0):
    """Accende e prepara il modello in background (risponde subito)."""
    if manager.budget_exceeded():
        raise HTTPException(409, "budget giornaliero superato")
    manager.last_activity = time.time()
    if hold_minutes:
        manager.set_hold(hold_minutes)
    _background(manager.ensure_ready("manuale"), "avvio")
    return {"ok": True, "phase": manager.phase}


@app.post("/control/stop")
async def control_stop():
    manager.set_hold(0)
    _background(manager.stop("manuale"), "spegnimento")
    return {"ok": True, "phase": manager.phase}


@app.post("/control/hold")
async def control_hold(minutes: float = 60):
    manager.set_hold(minutes)
    return {"ok": True, "hold_until": manager.status()["hold_until"]}


@app.post("/control/autostart")
async def control_autostart(enabled: bool = True):
    manager.set_autostart(enabled)
    return {"ok": True, "autostart": manager.autostart}


@app.post("/control/reload")
async def control_reload():
    """Rilegge config.yaml (nuova istanza / nuovo fornitore) senza riavviare il servizio."""
    await manager.reload()
    return manager.status()


# ---- Prometheus ----------------------------------------------------------

PHASES = ["stopped", "starting", "connecting", "loading_model", "running", "ready", "stopping", "error", "missing", "unknown"]


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    st = manager.status()
    inst = st["instance"] or {}
    labels = f'provider="{st["provider"]}",instance="{inst.get("id", "")}",gpu="{inst.get("gpu_name") or ""}"'
    lines = [f'gpu_gateway_phase{{{labels},phase="{p}"}} {int(st["phase"] == p)}' for p in PHASES]
    values = {
        "gpu_gateway_ready": int(st["ready"]),
        "gpu_gateway_tunnel_up": int(st["tunnel"]["up"]),
        "gpu_gateway_autostart": int(st["autostart"]),
        "gpu_gateway_active_requests": st["active_requests"],
        "gpu_gateway_idle_seconds": st["idle_seconds"],
        "gpu_gateway_cost_per_hour_dollars": st["cost_per_hour"],
        "gpu_gateway_cost_today_dollars": st["cost_today"],
        "gpu_gateway_cost_month_dollars": st["cost_month"],
        "gpu_gateway_gpu_hours_today": st["gpu_hours_today"],
        "gpu_gateway_session_hours": st["session_hours"],
        "gpu_gateway_requests_total": st["requests_total"],
        "gpu_gateway_requests_failed_total": st["requests_failed"],
        "gpu_gateway_starts_total": st["starts_total"],
        "gpu_gateway_hermes_up": int(bool(st["hermes_up"])),
    }
    extra = inst.get("extra") or {}
    if extra.get("gpu_util") is not None:
        values["gpu_gateway_gpu_util_percent"] = extra["gpu_util"]
    if extra.get("gpu_temp") is not None:
        values["gpu_gateway_gpu_temp_celsius"] = extra["gpu_temp"]
    lines += [f"{k}{{{labels}}} {v}" for k, v in values.items()]
    return "\n".join(lines) + "\n"
