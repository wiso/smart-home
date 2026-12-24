# hermes-controller — GPU on-demand per Hermes

Proxy OpenAI-compatibile (`http://172.22.0.1:18080/v1`) davanti a una GPU in cloud.
Alla prima richiesta accende l'istanza, apre il tunnel SSH, aspetta vLLM e inoltra;
dopo `timeouts.idle_seconds` senza richieste la spegne. Servizio systemd: `hermes-controller`.

```
hermes ──► :18080 gateway ──ssh -L──► istanza (vLLM :18000)
              │  └── API fornitore (vast.ai, ...): stato / start / stop
              └── /status /control/* /metrics ◄── Home Assistant (packages/gpu_gateway.yaml)
```

## Usare una nuova istanza
1. Creala sul fornitore con un'immagine che esponga vLLM (vast: template vLLM, porta 18000 interna)
   e la tua chiave SSH.
2. Dalle la label `hermes` (vast: *Instances → ⋯ → Change label*), oppure scrivi l'id in `config.yaml → instance.id`.
3. Dashboard HA **GPU / Hermes → Ricarica config**, oppure `curl -X POST 172.22.0.1:18080/control/reload`.

Host e porta SSH vengono letti dall'API a ogni accensione (cambiano tra un avvio e l'altro);
la chiave host della nuova istanza viene accettata al primo collegamento (`known_hosts.d/`).
Se cambia il modello, aggiorna `model.name` qui e il provider in `hermes/data/config.yaml`.

## Cambiare fornitore
- `provider.type: ssh` — qualunque macchina raggiungibile via SSH (server tuo, fornitore senza API):
  il gateway gestisce tunnel e monitoraggio, niente accensione/spegnimento.
- Fornitore con API (RunPod, Lambda, ...): un file `providers/<nome>.py` con una classe che
  implementa `GPUProvider` (`resolve`, `start`, `stop`, vedi `providers/vast.py`) e una riga in
  `providers/__init__.py`. Nient'altro cambia: HA e Hermes parlano solo col gateway.

## API
| | |
|---|---|
| `GET /status` | stato completo (fase, istanza, costi, eventi) |
| `POST /control/start?hold_minutes=N` | accende in background (opz. tiene accesa N min) |
| `POST /control/stop` | spegne subito |
| `POST /control/hold?minutes=N` | non spegnere per N min (0 = annulla) |
| `POST /control/autostart?enabled=false` | le richieste non accendono più la GPU (503) |
| `POST /control/reload` | rilegge `config.yaml` |
| `GET /metrics` | metriche Prometheus |

Fasi: `stopped → starting → connecting → loading_model → ready → stopping`, più `running`
(accesa ma tunnel chiuso), `error`, `missing` (istanza non trovata).

## Sicurezze
- `budget.max_daily_cost`: superato, spegne e disattiva l'avvio automatico (riattivalo da HA).
- `budget.max_session_hours`: spegnimento forzato dopo N ore di fila anche con hold.
- Avvisi HA (`automation.gpu_hermes_avvisi`): errore, controller irraggiungibile, budget, Hermes giù, >3 h accesa.
- I costi sono stimati da `dph_total` × tempo acceso (+ storage), salvati in `state.json`.

Log: `journalctl -u hermes-controller -f`
