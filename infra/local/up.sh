#!/usr/bin/env bash
# Start PaperLens on local models only:
#   Ollama (host GPU)   qwen3-8b-local (LLM, agent tools)  +  qwen2.5vl:3b (vision enrichment)
#   docker compose      Postgres/pgvector (:54329)  +  TEI embeddings bge-small (:8081)
#   backend             uvicorn on :8000 with local.env
#   frontend            static UI on :3000
# Logs: runtime/local_infra/{backend,frontend}.log      Stop: infra/local/down.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
RUN="$ROOT/runtime/local_infra"
mkdir -p "$RUN"

# 1. Models in Ollama. qwen3-8b-local = qwen3:8b with thinking disabled in the chat template
#    (Ollama 0.9's OpenAI API otherwise returns <think>...</think> inside the answer).
command -v ollama >/dev/null || { echo "ollama is not installed"; exit 1; }
ollama list | grep -q '^qwen3:8b' || ollama pull qwen3:8b
ollama list | grep -q '^qwen2.5vl:3b' || ollama pull qwen2.5vl:3b
if ! ollama list | grep -q '^qwen3-8b-local'; then
  tmpl="$(mktemp)"
  ollama show qwen3:8b --template > "$tmpl"
  python3 - "$tmpl" "$RUN/Modelfile.qwen3-local" <<'EOF'
import sys
t = open(sys.argv[1]).read()
old = "{{ if and $.IsThinkSet (not $.Think) -}}"
assert t.count(old) == 1, "unexpected qwen3 template"
t = t.replace(old, "{{ if true -}}")  # always open the reply with an empty <think></think>
open(sys.argv[2], "w").write(
    'FROM qwen3:8b\nTEMPLATE """' + t + '"""\nPARAMETER num_ctx 12288\nPARAMETER num_predict 4096\n')
EOF
  ollama create qwen3-8b-local -f "$RUN/Modelfile.qwen3-local"
fi

# 2. Postgres + TEI.
docker compose -f "$HERE/docker-compose.yml" up -d
echo -n "waiting for postgres and embeddings"
for _ in $(seq 1 90); do
  st="$(docker compose -f "$HERE/docker-compose.yml" ps --format '{{.Service}}={{.Health}}' | tr '\n' ' ')"
  [[ "$st" == *"postgres=healthy"* && "$st" == *"embeddings=healthy"* ]] && break
  echo -n "."; sleep 5
done
echo " $st"

# 3. Backend (creates the schema on startup; PGVector enables the vector extension).
if ! curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
  cd "$ROOT/src/backend"
  setsid nohup .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 \
    --env-file "$HERE/local.env" > "$RUN/backend.log" 2>&1 &
  echo $! > "$RUN/backend.pid"
fi

# 4. Frontend: static files plus a generated config.js pointing at the local API.
mkdir -p "$RUN/frontend"
cp -r "$ROOT/src/frontend/." "$RUN/frontend/"
sed -e 's|${PAPERLENS_API_URL}|http://127.0.0.1:8000|' -e 's|${SUPABASE_AUTH_URL}||' \
    -e 's|${SUPABASE_ANON_KEY}||' "$ROOT/src/frontend/config.template.js" > "$RUN/frontend/config.js"
if ! curl -fsS http://127.0.0.1:3000/ >/dev/null 2>&1; then
  setsid nohup python3 -m http.server 3000 --bind 127.0.0.1 --directory "$RUN/frontend" \
    > "$RUN/frontend.log" 2>&1 &
  echo $! > "$RUN/frontend.pid"
fi

echo -n "waiting for backend"
for _ in $(seq 1 60); do
  curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break
  echo -n "."; sleep 2
done
echo
curl -fsS http://127.0.0.1:8000/health && echo
echo "UI:  http://127.0.0.1:3000     API: http://127.0.0.1:8000/docs"
