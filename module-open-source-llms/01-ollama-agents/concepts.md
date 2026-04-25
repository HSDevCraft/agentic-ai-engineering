# Ollama: Local LLM Deployment

## What is Ollama?

Ollama is a tool for running large language models locally on your own hardware. It provides an OpenAI-compatible API, handles model downloading/management, and abstracts the complexity of running GGUF/GGML quantised models.

```
CLOUD LLM (OpenAI/Anthropic):     OLLAMA (local):
──────────────────────────         ──────────────────────────────────────
API key required              →    No API key needed
Pay per token                 →    Zero API cost (hardware cost only)
Data leaves your machine      →    100% private, data stays local
Requires internet             →    Works offline
Up to ~200K context           →    Model-dependent (typically 32K-128K)
Always up-to-date models      →    Manually update models
Low latency (fast GPUs)       →    Depends on your hardware
```

Ollama is ideal for: prototyping without API costs, privacy-sensitive data, offline environments, education.

---

## 1. How Ollama Works

### Model Quantisation

Modern LLMs are too large for consumer GPUs in full precision. Quantisation reduces model size by reducing the number of bits used to represent each weight.

```
Full precision (FP32):  70B model = ~280GB VRAM
Half precision (FP16):  70B model = ~140GB VRAM
4-bit quantised (Q4):   70B model = ~35GB VRAM  ← fits on 2× consumer GPUs

Quality trade-off: Q4 loses ~3-5% quality vs FP16
Speed trade-off:   Q4 is often faster (less memory bandwidth required)
```

Ollama uses GGUF format (successor to GGML), which supports mixed-precision quantisation — different layers of the model can use different precision levels.

### VRAM Requirements by Model Size

```
Model Size    Q4 VRAM     Q8 VRAM     Hardware
──────────────────────────────────────────────────
7B / 8B       ~5GB        ~8GB        RTX 3060 12GB
13B           ~8GB        ~14GB       RTX 3080 10GB
30B           ~20GB       ~32GB       RTX 4090 24GB
70B           ~40GB       ~70GB       2× RTX 4090
405B          ~230GB      ~400GB      Multi-GPU cluster
```

### Layer Offloading

If your VRAM isn't large enough, Ollama can offload some model layers to CPU/RAM:

```
# Ollama automatically balances GPU vs CPU
GPU layers: fast (nanoseconds per token)
CPU layers: slower (milliseconds per token)

With 8GB VRAM, a 13B Q4 model:
  8B of the model fits in GPU (fast layers)
  5B offloaded to CPU (slower layers)
  Result: slower than full GPU, faster than full CPU
```

---

## 2. Ollama API

Ollama provides an OpenAI-compatible API, so any code written for OpenAI works with Ollama by changing the base URL:

```python
from openai import OpenAI

# OpenAI (cloud)
client = OpenAI(api_key="sk-...")
# base_url defaults to https://api.openai.com/v1

# Ollama (local)
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"  # Required by client but not validated
)

# Same code works with both!
response = client.chat.completions.create(
    model="llama3.1",  # or "gpt-4o" for OpenAI
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### Available Endpoints

```
GET  /api/tags          → List installed models
POST /api/pull          → Download a model
POST /api/chat          → Chat completion (streaming by default)
POST /api/generate      → Text completion
POST /api/embeddings    → Generate embeddings
DELETE /api/delete      → Remove a model
GET  /api/show          → Model info (context size, quantisation, etc.)
```

---

## 3. Model Selection

```
GENERAL PURPOSE:
  llama3.1 (8B, 70B) → Best open-source general model
  mistral (7B)         → Fast, good for structured tasks
  gemma2 (9B, 27B)    → Google's open model, good reasoning

CODE:
  codellama (7B, 13B) → Code completion, explanation
  qwen2.5-coder       → Strong code generation
  deepseek-coder      → Excellent for coding tasks

FAST / SMALL:
  phi3 (3.8B)          → Microsoft, surprisingly capable for size
  tinyllama (1.1B)     → Tiny, <1GB, very limited
  qwen2.5 (0.5B-72B)  → Good quality/size ratio

REASONING:
  qwen2.5-72B         → Excellent reasoning
  llama3.1-70B        → Strong reasoning, large

MULTIMODAL (vision):
  llava               → Image + text understanding
  llama3.2-vision     → Meta's vision model

EMBEDDINGS:
  nomic-embed-text    → Fast, good quality local embeddings
  mxbai-embed-large   → Higher quality embeddings
```

---

## 4. Prompt Format Matters

Different models require different prompt formats. Using the wrong format produces poor results.

### Llama 3.1 Format

```
<|begin_of_text|>
<|start_header_id|>system<|end_header_id|>
You are a helpful assistant.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
What is Python?<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
```

### Mistral Format

```
<s>[INST] What is Python? [/INST]
```

### Gemma Format

```
<start_of_turn>user
What is Python?<end_of_turn>
<start_of_turn>model
```

**Important:** When using `client.chat.completions.create()`, Ollama handles the prompt formatting automatically. Only need to worry about this when using the raw `/api/generate` endpoint.

---

## 5. Performance Optimisation

### Context Window vs Speed

```
Context size affects:
  Memory usage: larger context = more VRAM
  Speed: larger context = slower per-token generation
  Quality: too-small context = model loses track of earlier content

Rule of thumb:
  For chat:    2K-8K context is usually sufficient
  For RAG:     8K-32K to fit retrieved chunks
  For analysis: 32K+ for long documents
```

### Concurrent Requests

```bash
# Ollama defaults to 1 concurrent request per model
# Increase for production use:
OLLAMA_NUM_PARALLEL=4 ollama serve

# Preload model into VRAM to avoid cold start:
OLLAMA_KEEP_ALIVE=24h ollama serve  # Keep model loaded for 24 hours
```

---

## 6. Multi-Model Routing Locally

```python
TASK_TO_MODEL = {
    "code":    "qwen2.5-coder:7b",
    "math":    "qwen2.5:7b",
    "general": "llama3.1:8b",
    "fast":    "phi3:mini",
}

def route_to_best_model(task_type: str, complexity: str) -> str:
    if complexity == "simple":
        return "phi3:mini"         # Fastest
    return TASK_TO_MODEL.get(task_type, "llama3.1:8b")
```

---

## 7. Interview Questions

**Q: What are the trade-offs of running LLMs locally with Ollama vs cloud APIs?**
A: Local: zero per-token cost, complete privacy, works offline, customisable. Cloud: faster (provider's GPU clusters), larger context windows, always up-to-date models, no hardware investment. The decision depends on: data sensitivity (local for sensitive data), volume (local for very high volume), latency requirements (cloud for fast generation), and team capability (cloud requires less infrastructure work).

**Q: What is quantisation and why does it matter?**
A: Quantisation reduces the number of bits used to represent model weights — from 32-bit floats to 4-bit integers. This reduces model size by 8× while sacrificing only 3-5% quality. It matters because it makes models that would require a $10,000 server (full precision 70B) run on consumer hardware ($1,500 GPU). GGUF format allows mixed-precision quantisation where important layers keep higher precision.

**Q: How do you use Ollama in a production multi-user system?**
A: Run Ollama with `OLLAMA_NUM_PARALLEL=N` for concurrent requests. Put it behind a load balancer with multiple Ollama instances on different machines. Add a queue (Redis/SQS) to absorb traffic spikes. Monitor GPU utilisation and queue depth. Keep the model loaded in VRAM with `OLLAMA_KEEP_ALIVE` to avoid cold starts on every request.
