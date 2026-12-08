#!/usr/bin/env bash
# Stop the local PaperLens stack. Data (Postgres, Prometheus and Grafana volumes, uploads) is kept;
# add --purge to also delete the docker volumes.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RUN="$(cd "$HERE/../.." && pwd)/runtime/local_infra"
for svc in backend frontend vllm; do
  if [[ -f "$RUN/$svc.pid" ]]; then
    kill "$(cat "$RUN/$svc.pid")" 2>/dev/null && echo "stopped $svc"
    rm -f "$RUN/$svc.pid"
  fi
done
if [[ "${1:-}" == "--purge" ]]; then
  docker compose -f "$HERE/docker-compose.yml" down -v
else
  docker compose -f "$HERE/docker-compose.yml" down
fi
# Free GPU memory held by Ollama (models reload on the next request).
for m in qwen3-8b-local qwen2.5vl:3b; do ollama stop "$m" 2>/dev/null; done
true
