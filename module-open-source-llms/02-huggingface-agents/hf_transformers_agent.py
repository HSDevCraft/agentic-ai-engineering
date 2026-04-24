"""
Module: Open Source LLMs - HuggingFace Transformers Agents
============================================================

Build agents using HuggingFace models directly.
Three approaches covered:
  1. HF Pipeline Agent   - run any HF model locally
  2. SmolAgents          - HuggingFace official agent framework
  3. HF Inference API    - free cloud inference, no GPU needed

Install:
    pip install transformers torch accelerate bitsandbytes
    pip install smolagents sentence-transformers
    pip install requests python-dotenv

For GPU: pip install torch --index-url https://download.pytorch.org/whl/cu121
"""

import os
import json
import re
from typing import Any, Callable, Dict, List, Optional

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
    from transformers import BitsAndBytesConfig
    import torch
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

try:
    from smolagents import CodeAgent, ToolCallingAgent, HfApiModel
    from smolagents import tool as smolagent_tool
    SMOL_AVAILABLE = True
except ImportError:
    SMOL_AVAILABLE = False


# =============================================================================
# 1. HuggingFace Model Loader with Quantization
# =============================================================================

class HFModelLoader:
    """Load HuggingFace models with memory-efficient quantization."""

    POPULAR_AGENT_MODELS = {
        "HuggingFaceTB/SmolLM2-1.7B-Instruct": "1.7B - very fast, minimal RAM",
        "microsoft/phi-3-mini-4k-instruct":      "3.8B - great instruction following",
        "Qwen/Qwen2.5-3B-Instruct":              "3B  - strong reasoning",
        "meta-llama/Llama-3.2-8B-Instruct":      "8B  - best general agent",
        "mistralai/Mistral-7B-Instruct-v0.3":    "7B  - good function calling",
        "Qwen/Qwen2.5-7B-Instruct":              "7B  - excellent coding",
        "Qwen/Qwen2.5-14B-Instruct":             "14B - strong all-around",
    }

    @staticmethod
    def load_4bit(model_id: str, device: str = "auto"):
        """
        Load a model with 4-bit quantization (NF4 via BitsAndBytes).
        Reduces VRAM by ~75% with minimal quality loss.
        """
        if not HF_AVAILABLE:
            raise ImportError("pip install transformers torch bitsandbytes accelerate")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map=device,
            trust_remote_code=True,
        )
        print(f"Loaded {model_id} on {next(model.parameters()).device}")
        return tokenizer, model

    @staticmethod
    def load_pipeline(model_id: str, task: str = "text-generation", use_4bit: bool = False):
        """Create a HuggingFace text-generation pipeline."""
        if not HF_AVAILABLE:
            raise ImportError("pip install transformers torch")

        kwargs: Dict[str, Any] = {
            "model": model_id,
            "device_map": "auto",
            "trust_remote_code": True,
        }
        if use_4bit:
            kwargs["model_kwargs"] = {
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            }
        return pipeline(task, **kwargs)


# =============================================================================
# 2. Pipeline-Based ReAct Agent
# =============================================================================

class HFPipelineAgent:
    """
    ReAct agent backed by any HuggingFace text-generation model.

    Works with instruction-tuned models:
      - Llama 3.x, Qwen 2.5, Mistral, Phi-3, SmolLM2, etc.

    No API key needed — fully local.
    """

    SYSTEM_MSG = (
        "You are a helpful AI agent. You have access to these tools:\n"
        "{tools}\n\n"
        "Always respond ONLY with valid JSON:\n"
        '  {"thought": "...", "action": "tool_name", "input": {...}}\n'
        'Use action="final_answer" with input={"answer": "..."} when done.'
    )

    def __init__(self, model_id: str, tools: List[Dict], use_4bit: bool = False):
        if not HF_AVAILABLE:
            raise ImportError("pip install transformers torch")
        self.pipe = HFModelLoader.load_pipeline(model_id, use_4bit=use_4bit)
        self.tools: Dict[str, Dict] = {t["name"]: t for t in tools}

    def run(self, query: str, max_iterations: int = 8) -> str:
        tools_desc = "\n".join(
            f"  - {t['name']}: {t['description']}" for t in self.tools.values()
        )
        system = self.SYSTEM_MSG.format(tools=tools_desc)

        conversation = [
            {"role": "system", "content": system},
            {"role": "user", "content": query},
        ]

        for i in range(max_iterations):
            prompt = self.pipe.tokenizer.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True
            )
            output = self.pipe(
                prompt,
                max_new_tokens=512,
                temperature=0.1,
                do_sample=True,
                return_full_text=False,
            )
            text = output[0]["generated_text"].strip()
            conversation.append({"role": "assistant", "content": text})

            # Parse JSON response
            data = self._parse_json(text)
            if not data:
                conversation.append({"role": "user", "content": "Error: respond with valid JSON only."})
                continue

            thought = data.get("thought", "")
            action = data.get("action", "")
            inp = data.get("input", {})

            print(f"  [{i+1}] {thought[:60]}... -> {action}")

            if action in ("final_answer", "finish", "done"):
                return inp.get("answer", str(inp))

            observation = self._call_tool(action, inp)
            conversation.append({"role": "user", "content": f"Observation: {observation}"})

        return "Max iterations reached."

    def _parse_json(self, text: str) -> Optional[Dict]:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group())
                except Exception:
                    pass
        return None

    def _call_tool(self, name: str, inp: Dict) -> str:
        tool = self.tools.get(name)
        if not tool:
            return f"Unknown tool: {name}. Available: {list(self.tools.keys())}"
        try:
            return str(tool["function"](**inp))
        except Exception as e:
            return f"Tool error: {e}"


# =============================================================================
# 3. SmolAgents — HuggingFace Official Agent Framework
# =============================================================================

class SmolAgentWrapper:
    """
    Thin wrapper around HuggingFace SmolAgents.

    Two agent types:
      - CodeAgent:        agent writes + executes Python
      - ToolCallingAgent: JSON-based tool dispatch
      - Needs HF_TOKEN for HfApiModel backend
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        agent_type: str = "tool_calling",
    ):
        if not SMOL_AVAILABLE:
            raise ImportError("pip install smolagents")
        self.model = HfApiModel(model_id=model_id)
        self.agent_type = agent_type
        self._tools: List[Any] = []

    def add_tool(self, func: Any):
        """Add a function decorated with @smolagent_tool."""
        self._tools.append(func)

    def run(self, query: str) -> str:
        if self.agent_type == "code":
            agent = CodeAgent(tools=self._tools, model=self.model)
        else:
            agent = ToolCallingAgent(tools=self._tools, model=self.model)
        return agent.run(query)


# =============================================================================
# 4. SmolAgent Tool Definitions
# =============================================================================

if SMOL_AVAILABLE:
    @smolagent_tool
    def web_search(query: str) -> str:
        """Search the web for up-to-date information.

        Args:
            query: The search query string.
        """
        # Replace with real search: DuckDuckGo, Tavily, SerpAPI
        return f"[Mock search results for: {query}]"

    @smolagent_tool
    def python_repl(code: str) -> str:
        """Execute a Python code snippet and return its stdout output.

        Args:
            code: Python source code to execute.
        """
        import io
        import contextlib
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(code, {})
            return buf.getvalue() or "(no output)"
        except Exception as e:
            return f"Error: {e}"

    @smolagent_tool
    def calculator(expression: str) -> str:
        """Evaluate a safe mathematical expression.

        Args:
            expression: A math expression using +, -, *, /, (, ), ^
        """
        allowed = set("0123456789+-*/().^ ")
        if not all(c in allowed for c in expression):
            return "Error: unsafe expression"
        return str(eval(expression.replace("^", "**")))


# =============================================================================
# 5. HuggingFace Inference API (no GPU required)
# =============================================================================

class HFInferenceAgent:
    """
    Use HF Inference API for free cloud inference.
    No local GPU needed.  Requires HF_TOKEN env var.

    Free-tier models include: Llama 3.x, Qwen 2.5, Mistral, Phi, etc.
    Sign up: https://huggingface.co/settings/tokens
    """

    def __init__(self, model_id: str = "meta-llama/Llama-3.2-3B-Instruct"):
        self.model_id = model_id
        self.api_url = (
            f"https://api-inference.huggingface.co/models/{model_id}"
            "/v1/chat/completions"
        )
        self.token = os.environ.get("HF_TOKEN", "")
        if not self.token:
            print("Warning: HF_TOKEN not set. Set it in your .env file.")

    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> str:
        import requests

        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        try:
            resp = requests.post(self.api_url, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            return f"API error: {e}"

    def run_agent(self, query: str) -> str:
        """Simple single-turn agent using the Inference API."""
        system = (
            "You are a helpful assistant. Answer concisely and accurately. "
            "If you don't know, say so."
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": query},
        ]
        return self.chat(messages)


# =============================================================================
# 6. Model Comparison Utility
# =============================================================================

def compare_hf_models(
    model_ids: List[str],
    prompts: List[str],
    use_api: bool = True,
) -> Dict[str, Any]:
    """
    Compare multiple HF models on the same prompts.
    Returns a dict with per-model latency and outputs.
    """
    import time

    results: Dict[str, Any] = {}
    for model_id in model_ids:
        agent = HFInferenceAgent(model_id) if use_api else None
        model_results = []
        for prompt in prompts:
            start = time.time()
            if agent:
                output = agent.run_agent(prompt)
            else:
                output = "(local execution skipped)"
            elapsed = time.time() - start
            model_results.append({
                "prompt": prompt[:60],
                "output_preview": output[:100],
                "latency_s": round(elapsed, 2),
            })
        results[model_id] = {"tests": model_results}
    return results


# =============================================================================
# 7. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("HUGGINGFACE TRANSFORMERS AGENTS")
    print("=" * 60)

    print("""
APPROACHES AVAILABLE:

1. LOCAL PIPELINE (requires hardware)
   - Any HuggingFace instruction model
   - 4-bit quantization: 75% VRAM reduction
   - Completely offline, zero cost

2. SMOLAGENTS (HuggingFace official framework)
   - CodeAgent:        agent writes + executes Python
   - ToolCallingAgent: JSON-based tool dispatch
   - Needs HF_TOKEN for HfApiModel backend

3. HF INFERENCE API (free cloud, no GPU)
   - Free tier: Llama, Qwen, Mistral, Phi, etc.
   - Set HF_TOKEN in your .env file
   - Rate limits apply on free tier

RECOMMENDED MODELS:
  speed/size:  HuggingFaceTB/SmolLM2-1.7B-Instruct
  balanced:    meta-llama/Llama-3.2-8B-Instruct
  best:        Qwen/Qwen2.5-14B-Instruct
    """)

    # SmolAgents demo
    if SMOL_AVAILABLE:
        print("SmolAgents ready. Example usage:")
        print("  wrapper = SmolAgentWrapper('Qwen/Qwen2.5-7B-Instruct')")
        print("  wrapper.add_tool(web_search)")
        print("  wrapper.add_tool(python_repl)")
        print("  result = wrapper.run('Search for LangGraph and summarize')")
    else:
        print("SmolAgents not installed: pip install smolagents")

    # HF Inference API demo
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        print("\nRunning HF Inference API test...")
        agent = HFInferenceAgent("meta-llama/Llama-3.2-3B-Instruct")
        answer = agent.run_agent("What is an AI agent? Answer in one sentence.")
        print(f"Response: {answer[:200]}")
    else:
        print("\nAdd HF_TOKEN to your .env to use the free HF Inference API.")
        print("  HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx")


if __name__ == "__main__":
    main()
