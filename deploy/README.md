# Serving contract

One large model at a time, served from head-node only, on one fixed address, behind
a proxy that always presents the same model name. Swapping the model must never
require a client change.

## Fixed points

- vLLM listens on `192.0.2.10:8320` with exactly one `--served-model-name`.
- The flight-recorder proxy on worker-node listens on `0.0.0.0:8000` and upstreams
  `http://192.0.2.10:8320` (`/etc/serving-proxy.env`).
- Clients always call model `local-model`. The proxy discovers the single backend
  model at startup and rewrites request and response identity to `local-model`,
  so the model below can change without touching any client.

Neither the port nor the proxy configuration changes when the backend model
changes. Only the container on head-node is replaced.

## Swap procedure

1. Stop the running model container on head-node.
2. Start the new one with `--port 8320` and a single `--served-model-name`.
3. `sudo systemctl restart serving-proxy.service` on worker-node, so the
   proxy re-discovers the backend model.

## Health checks

```bash
# backend on head-node: exactly one model
curl -s http://192.0.2.10:8320/v1/models

# proxy on worker-node: exactly one model, id must be local-model
curl -s http://192.0.2.10:8000/v1/models   # replace host with worker-node's address

# end to end: a completion returns text
curl -s http://<worker-node>:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-model","messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
```
