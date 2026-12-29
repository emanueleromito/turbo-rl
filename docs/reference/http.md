# HTTP control

With `control.enabled: true` a run serves a small HTTP API. [`turbo-rl ctl`](cli.md#turbo-rl-ctl) uses
it; this page is for calling it yourself.

The address is in `control.json` in the run directory while the run is going: `host`, `port` and the
process id, `pid`. Every request needs the token the run was started with.

```bash
curl -H "Authorization: Bearer $TURBO_RL_TOKEN" http://127.0.0.1:PORT/status
curl -X POST -H "Authorization: Bearer $TURBO_RL_TOKEN" \
     -d '{"train.learning_rate": 1e-6}' http://127.0.0.1:PORT/set
```

| Request | Effect |
|---|---|
| `GET /status` | Nothing changes |
| `POST /pause` | Hold the run after the current step |
| `POST /resume` | Let it go on |
| `POST /checkpoint` | Write a checkpoint after the current step |
| `POST /stop` | Write a checkpoint after the current step, then end the run |
| `POST /set` | Change config keys from the next step on. The body is a JSON object of [allowed keys](config.md#keys-the-control-api-can-change) and values. If one is wrong, none is changed |

Every successful request returns the status:

| Field | Meaning |
|---|---|
| `step` | Last finished step |
| `paused` | Whether a pause is on |
| `stop` | Whether a stop was asked for |
| `checkpoint_pending` | A checkpoint was asked for and not yet written |
| `pending_sets` | Changes not yet in effect |
| `overrides` | Changes in effect |

Errors return `{"error": "..."}`:

| Code | Reason |
|---|---|
| 400 | The body is not JSON, or a key or value is not allowed |
| 401 | Missing or wrong token |
| 404 | Unknown command, or the wrong method for it |

The server listens on `control.host`, by default only on the machine itself. The traffic is not
encrypted, so to reach it from elsewhere use an SSH tunnel.
