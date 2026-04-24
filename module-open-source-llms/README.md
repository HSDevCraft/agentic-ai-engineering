# Module: Open Source LLMs for Agentic AI

## Why Open Source?

| Factor | Proprietary (OpenAI) | Open Source (Ollama/HF) |
|--------|---------------------|-------------------------|
| **Cost** | Pay per token | Free after hardware |
| **Privacy** | Data sent to cloud | Fully local |
| **Latency** | Network dependent | Sub-100ms local |
| **Control** | Black-box | Full model access |
| **Fine-tuning** | Limited | Complete control |
| **Offline** | No | Yes |

---

## 🗂️ Module Structure

```
module-open-source-llms/
├── README.md                         ← This file
│
├── 01-ollama-agents/
│   ├── ollama_basics.py              ← Ollama setup + first agent
│   ├── ollama_tool_calling.py        ← Tool use with Ollama models
│   └── ollama_multi_model.py         ← Routing between local models
│
├── 02-huggingface-agents/
│   ├── hf_transformers_agent.py      ← HuggingFace Transformers agents
│   ├── hf_pipeline_agent.py          ← Pipeline-based agent
│   └── hf_smolagents.py              ← SmolAgents framework
│
├── 03-vllm-production/
│   ├── vllm_server_setup.py          ← vLLM as OpenAI-compatible server
│   ├── vllm_agent_client.py          ← Connecting agents to vLLM
│   └── docker-compose.yml            ← Production vLLM deployment
│
├── 04-local-rag/
│   ├── local_embeddings.py           ← Sentence Transformers embeddings
│   ├── local_rag_pipeline.py         ← Full local RAG (no API keys!)
│   └── chromadb_integration.py       ← ChromaDB + local models
│
├── 05-model-comparison/
│   ├── benchmark_agent_tasks.py      ← Compare models on agent tasks
│   ├── model_router.py               ← Route tasks to best model
│   └── results/
│       └── comparison_table.md       ← Model comparison results
│
└── 06-fine-tuning-agents/
    ├── lora_fine_tuning.py           ← LoRA fine-tuning for agents
    ├── dataset_preparation.py        ← Prepare agent training data
    └── evaluate_fine_tuned.py        ← Evaluate agent performance
```

---

## 🚀 Quick Start

### Install Ollama
```bash
# Windows / Mac / Linux
curl -fsSL https://ollama.ai/install.sh | sh

# Pull models
ollama pull llama3.2        # 3B - Fast, good for simple tasks
ollama pull llama3.1:8b     # 8B - Balanced performance
ollama pull qwen2.5:14b     # 14B - Strong reasoning
ollama pull mistral:7b      # 7B - Good instruction following
ollama pull phi3:mini       # 3.8B - Great for limited hardware
ollama pull codellama:7b    # 7B - Code generation
```

### Python Setup
```bash
pip install ollama langchain-ollama chromadb sentence-transformers
pip install transformers torch accelerate bitsandbytes
pip install vllm  # Linux only, for production serving
```

---

## 🤖 Open Source Model Recommendations for Agents

### By Task Type

| Task | Recommended Model | Size | Why |
|------|------------------|------|-----|
| **General Agent** | Llama 3.1 8B | 8B | Strong instruction following |
| **Code Agent** | CodeLlama 13B | 13B | Code understanding |
| **Reasoning** | Qwen2.5 14B | 14B | Superior reasoning |
| **Tool Use** | Mistral 7B | 7B | Good function calling |
| **Fast Tasks** | Phi-3 Mini | 3.8B | Low latency |
| **Embedding** | nomic-embed-text | 137M | Best local embeddings |
| **Reranking** | bge-reranker | 568M | Document reranking |

### Hardware Requirements

| Model Size | Min RAM | Recommended GPU |
|------------|---------|-----------------|
| 3-4B | 8 GB | RTX 3060 |
| 7-8B | 16 GB | RTX 3070/4060Ti |
| 13-14B | 32 GB | RTX 3090/4080 |
| 30B | 64 GB | RTX 4090 / A100 |
| 70B | 128 GB | A100 x2 |

---

## 🔑 Key Concepts

### 1. Quantization
Reduces model size while preserving most quality:
- **Q4_K_M**: Best quality/size tradeoff
- **Q8_0**: Near-full quality, 2x size
- **F16**: Full precision, largest

### 2. Context Window
- Most local models: 4K-128K tokens
- Larger context = more memory needed
- For agents: 32K+ recommended

### 3. System Prompt Formatting
Each model family uses a different chat template (handled automatically by Ollama and HF `apply_chat_template`):
- **Llama 3.x**: `<|system|>...

- **Qwen 2.5**: apply_chat_template handles formatting automatically
- **Mistral**: [INST]...[/INST] format
- **Phi-3**: system + user tokens handled by Ollama

Use ollama or HuggingFace apply_chat_template - they handle this automatically.

---

## Requirements

    pip install ollama langchain-ollama
    pip install transformers torch accelerate bitsandbytes sentence-transformers smolagents
    pip install chromadb pypdf docx2txt
    pip install vllm  # Linux only

---

## Learning Path

1. Start here    -> 01-ollama-agents/ollama_basics.py
2. Tool calling  -> 01-ollama-agents/ollama_tool_calling.py
3. Multi-model   -> 01-ollama-agents/ollama_multi_model.py
4. HF models     -> 02-huggingface-agents/hf_transformers_agent.py
5. Local RAG     -> 04-local-rag/local_rag_pipeline.py
6. Production    -> 03-vllm-production/vllm_server_setup.py
7. Benchmark     -> 05-model-comparison/model_router.py
8. Fine-tune     -> 06-fine-tuning-agents/lora_fine_tuning.py
