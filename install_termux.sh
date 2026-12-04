#!/data/data/com.termux/files/usr/bin/bash
set -e
pkg update -y && pkg upgrade -y
pkg install -y python redis clang cmake ninja git wget rust binutils

pip install --upgrade pip
CMAKE_ARGS="-DLLAMA_NATIVE=ON" pip install fastapi uvicorn openai numpy redis llama-cpp-python edge-tts python-multipart

mkdir -p models dreams vision_memories
if [ ! -f models/qwen2.5-1.5b-instruct-q4_k_m.gguf ]; then
  wget -O models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
    https://huggingface.co
fi

redis-server --daemonize yes
nohup python -m llama_cpp.server --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf --model_alias qwen2.5-1.5b --host 127.0.0.1 --port 8001 --n_ctx 2048 --n_threads 6 > llama.log 2>&1 &
sleep 3
nohup uvicorn app:app --host 127.0.0.1 --port 8000 > uvicorn.log 2>&1 &
echo "Lil_Bit is LIVE on Fold 6! Open http://localhost:8000 in Chrome/Samsung Internet."
