"""
Module: Open Source LLMs - vLLM Production Server
===================================================

vLLM: High-throughput LLM inference engine.
- 24x faster than HuggingFace Transformers
- OpenAI-compatible REST API
- Continuous batching (no idle GPU time)
- PagedAttention for efficient KV cache

Install (Linux/WSL recommended):
    pip install vllm

Windows: Use WSL2 or Docker
    docker run --runtime nvidia --gpus all \\
        -v ~/.cache/huggingface:/root/.cache/huggingface \\
        -p 8000:8000 \\
        vllm/vllm-openai:latest \\
        --model Qwen/Qwen2.5-7B-Instruct
"""

import os
import json
import time
import subprocess
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field


# =============================================================================
# 1. vLLM Server Configuration
# =============================================================================

@dataclass
class VLLMServerConfig:
    """Configuration for a vLLM server instance."""

    model: str = "Qwen/Qwen2.5-7B-Instruct"
    host: str = "0.0.0.0"
    port: int = 8000
    tensor_parallel_size: int = 1       # Number of GPUs
    max_model_len: int = 32768          # Max context tokens
    gpu_memory_utilization: float = 0.90
    max_num_seqs: int = 256             # Max concurrent sequences
    quantization: Optional[str] = None  # "awq", "gptq", "squeezellm"
    dtype: str = "auto"                 # "float16", "bfloat16", "float32"
    served_model_name: Optional[str] = None
    api_key: Optional[str] = None       # Optional auth

    # Recommended models by hardware tier
    MODELS_BY_VRAM = {
        "6GB":  "Qwen/Qwen2.5-3B-Instruct",
        "8GB":  "meta-llama/Llama-3.2-8B-Instruct",
        "16GB": "Qwen/Qwen2.5-7B-Instruct",
        "24GB": "Qwen/Qwen2.5-14B-Instruct",
        "40GB": "meta-llama/Llama-3.1-70B-Instruct",
        "80GB": "meta-llama/Llama-3.1-70B-Instruct",
    }

    def to_cli_args(self) -> List[str]:
        """Generate vLLM CLI arguments."""
        args = [
            "python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", self.model,
            "--host", self.host,
            "--port", str(self.port),
            "--tensor-parallel-size", str(self.tensor_parallel_size),
            "--max-model-len", str(self.max_model_len),
            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--max-num-seqs", str(self.max_num_seqs),
            "--dtype", self.dtype,
        ]
        if self.quantization:
            args += ["--quantization", self.quantization]
        if self.served_model_name:
            args += ["--served-model-name", self.served_model_name]
        if self.api_key:
            args += ["--api-key", self.api_key]
        return args

    def to_docker_command(self) -> str:
        """Generate Docker run command."""
        hf_cache = os.path.expanduser("~/.cache/huggingface")
        cmd_parts = [
            "docker run --runtime nvidia --gpus all",
            f"-v {hf_cache}:/root/.cache/huggingface",
            f"-p {self.port}:{self.port}",
            "--ipc=host",
        ]
        if self.api_key:
            cmd_parts.append(f"-e VLLM_API_KEY={self.api_key}")

        cmd_parts.append("vllm/vllm-openai:latest")
        cmd_parts.append(f"--model {self.model}")
        cmd_parts.append(f"--max-model-len {self.max_model_len}")
        cmd_parts.append(f"--gpu-memory-utilization {self.gpu_memory_utilization}")

        if self.quantization:
            cmd_parts.append(f"--quantization {self.quantization}")

        return " \\\n    ".join(cmd_parts)


# =============================================================================
# 2. vLLM Server Manager
# =============================================================================

class VLLMServerManager:
    """Start, stop, and health-check a local vLLM server."""

    def __init__(self, config: VLLMServerConfig):
        self.config = config
        self._process: Optional[subprocess.Popen] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.config.host}:{self.config.port}"

    def start(self, wait_seconds: int = 60) -> bool:
        """Start vLLM server and wait for it to become healthy."""
        import requests

        print(f"Starting vLLM server: {self.config.model}")
        print(f"URL: {self.base_url}")

        cmd = self.config.to_cli_args()
        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

        # Wait for health endpoint
        deadline = time.time() + wait_seconds
        while time.time() < deadline:
            try:
                resp = requests.get(f"{self.base_url}/health", timeout=2)
                if resp.status_code == 200:
                    print(f"vLLM server ready at {self.base_url}")
                    return True
            except Exception:
                pass
            time.sleep(2)
            print(".", end="", flush=True)

        print(f"\nServer did not start within {wait_seconds}s")
        return False

    def stop(self):
        """Stop the vLLM server."""
        if self._process:
            self._process.terminate()
            self._process.wait()
            print("vLLM server stopped.")

    def health_check(self) -> bool:
        """Check if the server is healthy."""
        import requests
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def list_models(self) -> List[str]:
        """List models available on the server."""
        import requests
        try:
            resp = requests.get(f"{self.base_url}/v1/models", timeout=5)
            data = resp.json()
            return [m["id"] for m in data.get("data", [])]
        except Exception:
            return []


# =============================================================================
# 3. vLLM Client (OpenAI-Compatible)
# =============================================================================

class VLLMClient:
    """
    OpenAI-compatible client for vLLM.
    Drop-in replacement for the OpenAI client pointing to local vLLM.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "dummy",         # vLLM accepts any key by default
        model: str = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._model = model
        self._session_model: Optional[str] = None

    def _get_model(self) -> str:
        """Auto-detect model from server if not specified."""
        if self._model:
            return self._model
        if self._session_model:
            return self._session_model
        models = self._fetch_models()
        if models:
            self._session_model = models[0]
            return self._session_model
        raise RuntimeError("No model specified and none found on server")

    def _fetch_models(self) -> List[str]:
        import requests
        try:
            resp = requests.get(
                f"{self.base_url}/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=5,
            )
            return [m["id"] for m in resp.json().get("data", [])]
        except Exception:
            return []

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stream: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """Send a chat completion request."""
        import requests

        payload = {
            "model": self._get_model(),
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
            **kwargs,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=120,
            stream=stream,
        )
        resp.raise_for_status()

        if stream:
            return self._handle_stream(resp)
        return resp.json()

    def _handle_stream(self, response) -> str:
        """Handle streaming response."""
        full_text = ""
        for line in response.iter_lines():
            if line:
                line = line.decode("utf-8")
                if line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        delta = chunk["choices"][0]["delta"].get("content", "")
                        full_text += delta
                        print(delta, end="", flush=True)
                    except Exception:
                        pass
        print()
        return full_text

    def chat_simple(self, user_message: str, system: str = None, **kwargs) -> str:
        """Simplified chat — returns just the text."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_message})

        result = self.chat(messages, **kwargs)
        return result["choices"][0]["message"]["content"]

    def get_usage_stats(self, response: Dict) -> Dict:
        """Extract token usage from response."""
        usage = response.get("usage", {})
        return {
            "input_tokens":  usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "total_tokens":  usage.get("total_tokens", 0),
        }


# =============================================================================
# 4. LangChain Integration with vLLM
# =============================================================================

def create_langchain_vllm_llm(
    base_url: str = "http://localhost:8000/v1",
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    temperature: float = 0.3,
):
    """
    Create a LangChain LLM backed by vLLM.
    
    Works with all LangChain chains and agents transparently.
    """
    try:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            openai_api_base=base_url,
            openai_api_key="dummy",
            model_name=model,
            temperature=temperature,
        )
    except ImportError:
        raise ImportError("pip install langchain-openai")


# =============================================================================
# 5. Performance Benchmarking
# =============================================================================

@dataclass
class BenchmarkResult:
    model: str
    total_requests: int
    successful: int
    failed: int
    latencies_ms: List[float] = field(default_factory=list)

    @property
    def p50(self): return sorted(self.latencies_ms)[len(self.latencies_ms) // 2] if self.latencies_ms else 0
    @property
    def p95(self): return sorted(self.latencies_ms)[int(len(self.latencies_ms) * 0.95)] if self.latencies_ms else 0
    @property
    def throughput_rps(self): return self.successful / (sum(self.latencies_ms) / 1000) if self.latencies_ms else 0

    def print(self):
        print(f"Model: {self.model}")
        print(f"  Requests: {self.successful}/{self.total_requests} succeeded")
        print(f"  Latency:  p50={self.p50:.0f}ms  p95={self.p95:.0f}ms")
        print(f"  Throughput: {self.throughput_rps:.1f} req/s")


def benchmark_vllm(
    client: VLLMClient,
    prompts: List[str],
    concurrent: int = 4,
    max_tokens: int = 200,
) -> BenchmarkResult:
    """Benchmark vLLM throughput and latency."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    latencies: List[float] = []
    successes = 0
    failures = 0
    lock = __import__("threading").Lock()

    def run_request(prompt: str):
        nonlocal successes, failures
        start = time.time()
        try:
            client.chat_simple(prompt, max_tokens=max_tokens)
            elapsed = (time.time() - start) * 1000
            with lock:
                latencies.append(elapsed)
                successes += 1
        except Exception:
            with lock:
                failures += 1

    with ThreadPoolExecutor(max_workers=concurrent) as executor:
        futures = [executor.submit(run_request, p) for p in prompts]
        for _ in as_completed(futures):
            pass

    model = client._get_model() if not client._model else client._model
    return BenchmarkResult(
        model=model,
        total_requests=len(prompts),
        successful=successes,
        failed=failures,
        latencies_ms=latencies,
    )


# =============================================================================
# 6. Docker Compose Generator
# =============================================================================

def generate_docker_compose(configs: List[VLLMServerConfig], output_path: str = None) -> str:
    """Generate a docker-compose.yml for multiple vLLM instances."""
    services = {}
    for i, cfg in enumerate(configs):
        name = f"vllm_{cfg.model.split('/')[-1].lower().replace('.', '_').replace('-', '_')}"
        services[name] = {
            "image": "vllm/vllm-openai:latest",
            "runtime": "nvidia",
            "deploy": {"resources": {"reservations": {"devices": [{"capabilities": ["gpu"]}]}}},
            "ports": [f"{cfg.port}:8000"],
            "volumes": ["~/.cache/huggingface:/root/.cache/huggingface"],
            "ipc": "host",
            "command": f"--model {cfg.model} --max-model-len {cfg.max_model_len}",
            "healthcheck": {
                "test": "curl -f http://localhost:8000/health || exit 1",
                "interval": "30s", "timeout": "10s", "retries": 3,
            },
        }

    import yaml
    content = yaml.dump({"version": "3.8", "services": services}, default_flow_style=False)

    if output_path:
        with open(output_path, "w") as f:
            f.write(content)
    return content


# =============================================================================
# 7. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("vLLM PRODUCTION SERVER")
    print("=" * 60)

    cfg = VLLMServerConfig(
        model="Qwen/Qwen2.5-7B-Instruct",
        port=8000,
        max_model_len=32768,
        gpu_memory_utilization=0.90,
    )

    print("\n📌 CLI COMMAND TO START vLLM:")
    print("-" * 40)
    print(" ".join(cfg.to_cli_args()))

    print("\n📌 DOCKER COMMAND:")
    print("-" * 40)
    print(cfg.to_docker_command())

    print("\n📌 CLIENT USAGE:")
    print("-" * 40)
    print("""
# Connect to running vLLM server
client = VLLMClient(
    base_url="http://localhost:8000/v1",
    model="Qwen/Qwen2.5-7B-Instruct"
)

# Simple chat
answer = client.chat_simple(
    "What is the capital of France?",
    system="Answer in one word."
)

# Stream response
answer = client.chat_simple("Write a poem", stream=True)

# Structured output
result = client.chat(
    messages=[{"role": "user", "content": "List 3 cities in JSON"}],
    response_format={"type": "json_object"}
)
    """)

    print("\n📌 LANGCHAIN INTEGRATION:")
    print("-" * 40)
    print("""
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

llm = create_langchain_vllm_llm(
    base_url="http://localhost:8000/v1",
    model="Qwen/Qwen2.5-7B-Instruct"
)

# Use exactly like ChatOpenAI — all LangChain features work!
response = llm.invoke("What is vLLM?")
    """)

    print("\n📌 PERFORMANCE vs HuggingFace:")
    print("-" * 40)
    comparison = {
        "HuggingFace Transformers": {"throughput_rps": 1,  "latency_p95_ms": 5000},
        "vLLM (batch=1)":           {"throughput_rps": 10, "latency_p95_ms": 800},
        "vLLM (batch=32)":          {"throughput_rps": 60, "latency_p95_ms": 1200},
        "vLLM (batch=256)":         {"throughput_rps": 200,"latency_p95_ms": 3000},
    }
    for name, stats in comparison.items():
        print(f"  {name:<35} {stats['throughput_rps']:>4} req/s  p95={stats['latency_p95_ms']}ms")


if __name__ == "__main__":
    main()
