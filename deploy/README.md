# Serving contract

One large model at a time, served from gx10-01 only, on one fixed address, behind
a proxy that always presents the same model name. Swapping the model must never
require a client change.

## Fixed points

- vLLM listens on `10.100.40.1:8320` with exactly one `--served-model-name`.
- The flight-recorder proxy on gx10-02 listens on `0.0.0.0:8000` and upstreams
  `http://10.100.40.1:8320` (`/etc/model-flight-recorder.env`).
- Clients always call model `clara-main`. The proxy discovers the single backend
  model at startup and rewrites request and response identity to `clara-main`,
  so the model below can change without touching any client.

Neither the port nor the proxy configuration changes when the backend model
changes. Only the container on gx10-01 is replaced.

## Swap procedure

1. Stop the running model container on gx10-01.
2. Start the new one with `--port 8320` and a single `--served-model-name`.
3. `sudo systemctl restart model-flight-recorder.service` on gx10-02, so the
   proxy re-discovers the backend model.

## Health checks

```bash
# backend on gx10-01: exactly one model
curl -s http://10.100.40.1:8320/v1/models

# proxy on gx10-02: exactly one model, id must be clara-main
curl -s http://10.100.40.1:8000/v1/models   # replace host with gx10-02's address

# end to end: a completion returns text
curl -s http://<gx10-02>:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"clara-main","messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
```
