# hermes-controller — on-demand GPU for Hermes

OpenAI-compatible proxy (`http://172.22.0.1:18080/v1`) in front of a cloud GPU.
On the first request it starts the instance, opens the SSH tunnel, waits for vLLM and forwards;
after `timeouts.idle_seconds` without requests it stops the instance. systemd service: `hermes-controller`.

```
hermes ──► :18080 gateway ──ssh -L──► instance (vLLM :18000)
              │  └── provider API (vast.ai, ...): status / start / stop
              └── /status /control/* /metrics ◄── Home Assistant (packages/gpu_gateway.yaml)
```

## Using a new instance
1. Create it on the provider with an image that serves vLLM (vast: vLLM template, internal port 18000)
   and your SSH key.
2. Give it the label `hermes` (vast: *Instances → ⋯ → Change label*), or put its id in `config.yaml → instance.id`.
3. HA dashboard **GPU / Hermes → Reload config**, or `curl -X POST 172.22.0.1:18080/control/reload`.

SSH host and port are read from the API on every start (they change between starts);
the new instance's host key is accepted on first connect (`known_hosts.d/`).
If the model changes, update `model.name` here and the provider in `hermes/data/config.yaml`.

## Switching provider
- `provider.type: ssh` — any machine reachable over SSH (your own server, a provider without an API):
  the gateway handles the tunnel and monitoring, no start/stop.
- A provider with an API (RunPod, Lambda, ...): a `providers/<name>.py` file with a class that
  implements `GPUProvider` (`resolve`, `start`, `stop`, see `providers/vast.py`) and one line in
  `providers/__init__.py`. Nothing else changes: HA and Hermes only talk to the gateway.

## API
| | |
|---|---|
| `GET /status` | full status (phase, instance, costs, events) |
| `POST /control/start?hold_minutes=N` | start in the background (optionally keep it on for N min) |
| `POST /control/stop` | stop now |
| `POST /control/hold?minutes=N` | do not stop for N min (0 = cancel) |
| `POST /control/autostart?enabled=false` | requests no longer start the GPU (503) |
| `POST /control/reload` | re-read `config.yaml` |
| `GET /metrics` | Prometheus metrics |

Phases: `stopped → starting → connecting → loading_model → ready → stopping`, plus `running`
(instance on but tunnel closed), `error`, `missing` (instance not found).

## Safety nets
- `budget.max_daily_cost`: when exceeded, stop and disable autostart (re-enable it from HA).
- `budget.max_session_hours`: forced stop after N hours in a row, even with hold.
- HA alerts (`automation.gpu_hermes_alerts`): error, controller unreachable, budget, Hermes down, on for >3 h.
- Costs are estimated from `dph_total` × running time (+ storage) and saved in `state.json`.

## Install
```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt
sudo cp hermes-controller.service /etc/systemd/system/ && sudo systemctl enable --now hermes-controller
```

Logs: `journalctl -u hermes-controller -f`
