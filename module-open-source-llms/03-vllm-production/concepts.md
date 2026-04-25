# vLLM: High-Throughput LLM Serving

## What is vLLM?

vLLM is a fast LLM inference engine designed for production serving. It is the standard choice for deploying open-source models at scale.

```
Throughput comparison (Llama 3.1 8B, A100 GPU):
  Hugging Face naive:  ~30 tokens/second
  Ollama:              ~80 tokens/second
  vLLM:                ~2,000 tokens/second (continuous batching)

Why such a large gap?
  vLLM uses PagedAttention — a kernel-level optimization that:
  1. Eliminates memory waste from KV cache padding
  2. Allows efficient batching of requests with different lengths
  3. Achieves near 100% GPU utilisation vs ~30% for naive serving
```

---

## 1. The Core Innovation: PagedAttention

### The Memory Problem

For each token the model generates, it needs to store a KV (key-value) cache. With variable-length requests, naive implementations waste memory:

```
NAIVE KV CACHE ALLOCATION:

Request A (100 tokens output): allocate 8192 token slots (max length)
Request B (50 tokens output):  allocate 8192 token slots
Request C (200 tokens output): allocate 8192 token slots

Memory used: 3 × 8192 = 24,576 slots
Memory actually needed: 100 + 50 + 200 = 350 slots
Waste: 98.5%!

WITH PAGEDATTENTION:
  Allocate in fixed-size "pages" of 16 tokens each
  Request A: allocate 7 pages (100/16 = 6.25, round up)
  Request B: allocate 4 pages
  Request C: allocate 13 pages
  Memory used: 24 pages (384 slots)
  Near-zero waste!
```

### Continuous Batching

Traditional serving waits for all requests in a batch to finish before starting new ones. vLLM's continuous batching inserts new requests into the batch as soon as any request finishes:

```
STATIC BATCHING:
  Batch [A, B, C]:
    A finishes at step 50  → waits idle
    B finishes at step 100 → waits idle
    C finishes at step 200 → batch ends
    New batch [D, E, F] starts at step 200
    GPU idle: 50% of time

CONTINUOUS BATCHING:
  Step 50:  A finishes → D enters batch immediately
  Step 100: B finishes → E enters batch
  Step 200: C finishes → F enters batch
  GPU idle: ~0%
  Throughput: 2-4× improvement
```

---

## 2. OpenAI-Compatible Server

vLLM serves an OpenAI-compatible API, so all existing code works:

```bash
# Start vLLM server
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --dtype float16 \
    --max-model-len 32768 \
    --tensor-parallel-size 1 \
    --port 8000
```

```python
from openai import OpenAI

# vLLM server (local)
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed"  # vLLM doesn't require auth by default
)

# Works exactly like OpenAI
response = client.chat.completions.create(
    model="meta-llama/Llama-3.1-8B-Instruct",
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=100,
    temperature=0.7
)
```

---

## 3. Multi-GPU Tensor Parallelism

For models that don't fit on a single GPU, split across multiple:

```bash
# Run a 70B model across 4 GPUs
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3.1-70B-Instruct \
    --tensor-parallel-size 4 \    # Split model across 4 GPUs
    --dtype float16 \
    --max-model-len 32768

# Required VRAM:
# 70B at FP16 = ~140GB
# 4× A100 80GB = 320GB available → sufficient
```

### When to Use Which Parallelism

```
TENSOR PARALLELISM (--tensor-parallel-size N):
  → Split single model across N GPUs
  → Use when model doesn't fit on 1 GPU
  → All N GPUs must be in same server (low latency interconnect required)

PIPELINE PARALLELISM:
  → Split model layers across GPUs sequentially
  → Use for very large models across multiple servers
  → Higher latency per request than tensor parallel

DATA PARALLELISM (multiple vLLM instances):
  → Run same model on multiple separate servers
  → Use when model fits on 1 GPU but need more throughput
  → Load balance with nginx or AWS ALB
```

---

## 4. Docker Production Deployment

```yaml
# docker-compose.yml
version: '3.8'

services:
  vllm-server:
    image: vllm/vllm-openai:latest
    command:
      - "--model=Qwen/Qwen2.5-7B-Instruct"
      - "--dtype=float16"
      - "--max-model-len=32768"
      - "--port=8000"
      - "--tensor-parallel-size=1"
    volumes:
      - ~/.cache/huggingface:/root/.cache/huggingface
    ports:
      - "8000:8000"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    environment:
      - HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
```

---

## 5. Performance Tuning

```python
# Key parameters that affect performance:

# --max-model-len: Maximum sequence length
# Shorter = more concurrent requests fit in memory
# Longer = can handle long documents
# Start with 32768, reduce if OOM

# --gpu-memory-utilization: Fraction of GPU memory for KV cache
# Default: 0.9 (90%)
# Increase for higher throughput, decrease to avoid OOM
python -m vllm.entrypoints.openai.api_server \
    --gpu-memory-utilization 0.95

# --max-num-seqs: Maximum concurrent requests
# Higher = better throughput, more memory needed
# Lower = less memory, lower latency for individual requests

# Quantisation options:
--quantization awq   # AWQ 4-bit (fastest, good quality)
--quantization gptq  # GPTQ 4-bit
--quantization bitsandbytes  # BnB 4-bit (slowest but easiest)
```

---

## 6. Monitoring vLLM

```python
# vLLM exposes Prometheus metrics at /metrics
import requests

def get_vllm_metrics(server_url: str) -> dict:
    response = requests.get(f"{server_url}/metrics")
    # Parse Prometheus format
    metrics = parse_prometheus_metrics(response.text)
    
    return {
        "pending_requests": metrics.get("vllm:num_requests_waiting"),
        "running_requests": metrics.get("vllm:num_requests_running"),
        "gpu_cache_usage": metrics.get("vllm:gpu_cache_usage_perc"),
        "tokens_per_second": metrics.get("vllm:avg_generation_throughput_toks_per_s")
    }
```

---

## 7. vLLM vs Ollama vs HuggingFace

| Feature | vLLM | Ollama | HuggingFace |
|---------|------|--------|-------------|
| **Throughput** | Very high (PagedAttention) | Medium | Low (naive) |
| **Ease of setup** | Medium | Very easy | Complex |
| **GPU support** | NVIDIA (best), AMD | NVIDIA, CPU | NVIDIA, CPU |
| **Quantisation** | AWQ, GPTQ, FP8 | GGUF | BnB, GPTQ |
| **Multi-GPU** | ✅ Tensor parallel | ❌ | ✅ (complex) |
| **Best for** | Production serving | Development | Research/fine-tuning |
| **OpenAI compat.** | ✅ | ✅ | With extra work |

---

## 8. Interview Questions

**Q: What is PagedAttention and why is it important?**
A: PagedAttention manages the KV cache using fixed-size memory pages (similar to OS virtual memory paging), eliminating the memory waste from pre-allocating maximum-length buffers for every request. This allows near-100% GPU memory utilisation and enables continuous batching — dynamically adding new requests as slots become available. Combined, these achieve 2-24× higher throughput compared to naive serving.

**Q: When would you choose vLLM over Ollama?**
A: vLLM for production use cases requiring high throughput (>10 concurrent users), multi-GPU deployment, or professional SLA requirements. Ollama for development, prototyping, single-user deployments, and when simplicity matters more than throughput. vLLM's setup complexity and GPU requirements are overkill for dev environments; Ollama's simplicity is insufficient for production serving.

**Q: How do you deploy a 70B parameter model in production with limited GPU budget?**
A: Options in order of cost: (1) Use a smaller quantised model (AWQ 4-bit 70B on 2× 40GB GPUs); (2) Use a 32B model which fits on 2× 24GB GPUs; (3) API-based deployment (replicate.com, Together.ai) — avoid the hardware cost entirely; (4) Use a smaller model (8B AWQ) with fine-tuning to match 70B quality for your specific task.
