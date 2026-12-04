#!/usr/bin/env bash
set -e

echo "Clearing ports 8000 and 8001..."
fuser -k 8000/tcp 8001/tcp 2>/dev/null || true
pkill -9 -f "uvicorn|app.py|llama_cpp.server|mock_llms.py" 2>/dev/null || true
sleep 1

echo "Starting Redis..."
redis-server --daemonize yes

echo "Starting Qwen2.5-1.5B on port 8001..."
nohup python3 -m llama_cpp.server \
  --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --model_alias qwen2.5-1.5b \
  --port 8001 \
  --n_ctx 1024 \
  --n_batch 128 \
  --n_threads 2 > llama_server.log 2>&1 &

echo "Waiting for model to load..."
sleep 8

echo "Starting Lil_Bit Cognitive Matrix on port 8000..."
exec uvicorn app:app --host 0.0.0.0 --port 8000
