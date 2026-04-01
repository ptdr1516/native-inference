#!/bin/bash
set -eo pipefail

echo "=== STARTING GPU EXECUTION SCRIPT ==="

# --- MANDATORY CLEANUP TRAP ---
cleanup() {
  echo "Cleaning up processes to prevent idle GPU billing..."
  pkill -f vllm || true
  pkill -f uvicorn || true
  if [ ! -z "$NVIDIA_SMI_PID" ]; then
    kill $NVIDIA_SMI_PID 2>/dev/null || true
  fi
}
trap cleanup EXIT

# Disarm any zombie processes mapping to standard port before initialization
pkill -f vllm || true
sleep 2

# 1. Disk Space Check
echo "Checking disk space (Require ~15GB free)..."
df -h
AVAILABLE_SPACE=$(df -k . | awk 'NR==2 {print $4}')
if [ "$AVAILABLE_SPACE" -lt 15000000 ]; then
    echo "WARNING: Less than 15GB free space! Model download may fail."
else
    echo "Disk space OK."
fi

# 2. HuggingFace Auth Handling (uncomment locally if needed)
export HF_HOME=~/.cache/huggingface
# export HUGGING_FACE_HUB_TOKEN="your_token_here"

# 3. Setup Python Env
echo "Setting up Virtual Environment..."
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 4. Create results dir
mkdir -p results

# 5. GPU Monitoring Background Snapshot
echo "Starting GPU monitoring..."
echo "timestamp,utilization.gpu,memory.used,memory.total" > results/gpu_monitor.csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 1 >> results/gpu_monitor.csv &
NVIDIA_SMI_PID=$!

# 6. Model Variables & Fallback Logic
PRIMARY_MODEL="casperhansen/llama-3-8b-instruct-awq"
FALLBACK_MODEL="mistralai/Mistral-7B-Instruct-v0.2"
ACTIVE_MODEL=""

echo "Attempting to start vLLM with Primary Model: $PRIMARY_MODEL"
python -m vllm.entrypoints.openai.api_server \
  --model $PRIMARY_MODEL \
  --quantization awq \
  --dtype auto \
  --gpu-memory-utilization 0.9 \
  --max-model-len 4096 \
  --enforce-eager \
  --max-num-seqs 16 > results/vllm.log 2>&1 &
VLLM_PID=$!

TIMEOUT=300
WAIT_INTERVAL=5
ELAPSED=0
SERVER_READY=false

until curl -s -f http://localhost:8000/v1/models > /dev/null; do
  if [ $ELAPSED -ge $TIMEOUT ]; then
    echo "vLLM Primary timeout reached."
    break
  fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    echo "vLLM Primary process crashed."
    break
  fi
  echo "Waiting for vLLM (Primary)... Elapsed: ${ELAPSED}s"
  sleep $WAIT_INTERVAL
  ELAPSED=$((ELAPSED + WAIT_INTERVAL))
done

if curl -s -f http://localhost:8000/v1/models > /dev/null; then
  SERVER_READY=true
  ACTIVE_MODEL=$PRIMARY_MODEL
fi

# Try Fallback if Primary failed
if [ "$SERVER_READY" = false ]; then
    echo "Primary model failed to load or timed out. Killing process."
    kill $VLLM_PID 2>/dev/null || true
    
    echo "Starting FALLBACK model: $FALLBACK_MODEL"
    python -m vllm.entrypoints.openai.api_server \
      --model $FALLBACK_MODEL \
      --dtype auto \
      --gpu-memory-utilization 0.9 \
      --max-model-len 4096 \
      --enforce-eager \
      --max-num-seqs 16 > results/vllm_fallback.log 2>&1 &
    VLLM_PID=$!
    
    ELAPSED=0
    until curl -s -f http://localhost:8000/v1/models > /dev/null; do
      if [ $ELAPSED -ge $TIMEOUT ]; then
        echo "vLLM Fallback timeout reached."
        break
      fi
      if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "vLLM Fallback process crashed."
        break
      fi
      echo "Waiting for vLLM (Fallback)... Elapsed: ${ELAPSED}s"
      sleep $WAIT_INTERVAL
      ELAPSED=$((ELAPSED + WAIT_INTERVAL))
    done

    if curl -s -f http://localhost:8000/v1/models > /dev/null; then
      SERVER_READY=true
      ACTIVE_MODEL=$FALLBACK_MODEL
    fi
fi

if [ "$SERVER_READY" = false ]; then
    echo "CRITICAL ERROR: Both Primary and Fallback models failed to load. Exiting."
    exit 1
fi

echo "vLLM Server is UP!"
echo "Using model: $ACTIVE_MODEL" | tee results/model_info.txt

# 7. Start FastAPI Wrapper
echo "Starting FastAPI Wrapper..."
uvicorn app:app --host 0.0.0.0 --port 9000 > results/wrapper.log 2>&1 &
FASTAPI_PID=$!

FASTAPI_TIMEOUT=60
ELAPSED=0

until curl -s -f http://localhost:9000/health > /dev/null; do
  if [ $ELAPSED -ge $FASTAPI_TIMEOUT ]; then
    echo "FastAPI failed to start."
    exit 1
  fi
  echo "Waiting for FastAPI Wrapper..."
  sleep 2
  ELAPSED=$((ELAPSED + 2))
done

echo "FastAPI Wrapper is UP!"

# 8. Run Benchmark
echo "STARTING BENCHMARK SCRIPT..."
python benchmark.py

echo "Benchmark Complete! Cleanup trap will handle shutdown automatically."
