"""
Module: Open Source LLMs - LoRA Fine-Tuning for Agents
========================================================

Fine-tune open-source models to become better agents:
- Better tool-calling format adherence
- Domain-specific knowledge
- Custom ReAct style
- Reduced hallucinations on your data

Stack: PEFT (LoRA) + TRL (SFT Trainer) + HuggingFace Transformers

Install:
    pip install peft trl transformers torch accelerate bitsandbytes
    pip install datasets wandb  # optional: tracking

Cost comparison:
    Fine-tuning 7B model on 1000 examples:
    - Google Colab A100 (free tier): ~2 hours
    - RunPod A100 ($1.99/hr):        ~1 hour = $2
    - Result: model customised to your specific tasks
"""

import os
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# =============================================================================
# 1. Training Data Structures
# =============================================================================

@dataclass
class AgentTrainingExample:
    """A single training example for agent fine-tuning."""
    instruction: str                    # the user query
    tools: List[Dict[str, Any]]        # available tools
    trajectory: List[Dict[str, str]]   # thought/action/observation steps
    final_answer: str                  # correct final answer
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_conversation(self, format: str = "llama3") -> List[Dict[str, str]]:
        """Convert to chat format for training."""
        tools_str = json.dumps(self.tools, indent=2)

        system = (
            "You are a helpful AI agent. Use the provided tools to answer questions.\n\n"
            f"Available tools:\n{tools_str}\n\n"
            "For each step respond with:\n"
            '{"thought": "...", "action": "tool_name", "input": {...}}\n'
            'When done: {"thought": "...", "action": "final_answer", "input": {"answer": "..."}}'
        )

        messages = [{"role": "system", "content": system}]
        messages.append({"role": "user", "content": self.instruction})

        for step in self.trajectory:
            if step["role"] == "assistant":
                messages.append({"role": "assistant", "content": step["content"]})
            elif step["role"] == "tool":
                messages.append({"role": "user", "content": f"Observation: {step['content']}"})

        # Final answer as last assistant turn
        final = json.dumps({
            "thought": "I have enough information to answer.",
            "action": "final_answer",
            "input": {"answer": self.final_answer}
        })
        messages.append({"role": "assistant", "content": final})

        return messages


# =============================================================================
# 2. Dataset Preparation
# =============================================================================

SAMPLE_TRAINING_EXAMPLES = [
    AgentTrainingExample(
        instruction="What is 25 multiplied by 48?",
        tools=[{"name": "calculator", "description": "Evaluate math expressions"}],
        trajectory=[
            {"role": "assistant", "content": '{"thought": "I need to calculate 25 * 48", "action": "calculator", "input": {"expression": "25 * 48"}}'},
            {"role": "tool",      "content": "1200"},
        ],
        final_answer="25 multiplied by 48 is 1200.",
    ),
    AgentTrainingExample(
        instruction="Search for the latest news about Python 3.13 features",
        tools=[{"name": "web_search", "description": "Search the web"}],
        trajectory=[
            {"role": "assistant", "content": '{"thought": "I should search for Python 3.13 features", "action": "web_search", "input": {"query": "Python 3.13 new features 2024"}}'},
            {"role": "tool",      "content": "Python 3.13 includes: free-threaded mode (PEP 703), improved REPL, JIT compiler experiments..."},
        ],
        final_answer="Python 3.13 introduces experimental free-threaded mode (no GIL), an improved interactive REPL, and early JIT compiler experiments.",
    ),
    AgentTrainingExample(
        instruction="What is the weather in Tokyo and what should I wear?",
        tools=[
            {"name": "get_weather", "description": "Get weather for a city"},
            {"name": "get_advice",  "description": "Get clothing advice based on weather"},
        ],
        trajectory=[
            {"role": "assistant", "content": '{"thought": "First I need the current weather in Tokyo", "action": "get_weather", "input": {"city": "Tokyo"}}'},
            {"role": "tool",      "content": '{"temp": 18, "condition": "partly cloudy", "humidity": 65}'},
            {"role": "assistant", "content": '{"thought": "Now I can give clothing advice based on 18°C partly cloudy weather", "action": "get_advice", "input": {"temp": 18, "condition": "partly cloudy"}}'},
            {"role": "tool",      "content": "Light jacket recommended, consider umbrella"},
        ],
        final_answer="Tokyo is currently 18°C and partly cloudy. I'd recommend wearing a light jacket and optionally bringing an umbrella.",
    ),
]


def prepare_dataset(
    examples: List[AgentTrainingExample],
    output_path: str = "agent_training_data.jsonl",
    format: str = "llama3",
) -> int:
    """
    Prepare training data in JSONL format for SFT.
    Returns the number of examples written.
    """
    written = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            conversation = ex.to_conversation(format=format)
            record = {
                "messages": conversation,
                "metadata": ex.metadata,
            }
            f.write(json.dumps(record) + "\n")
            written += 1

    print(f"Dataset saved: {output_path} ({written} examples)")
    return written


def load_dataset_from_jsonl(path: str):
    """Load JSONL dataset (returns HuggingFace Dataset if available)."""
    try:
        from datasets import Dataset
        records = []
        with open(path) as f:
            for line in f:
                records.append(json.loads(line))
        return Dataset.from_list(records)
    except ImportError:
        print("Install: pip install datasets")
        records = []
        with open(path) as f:
            for line in f:
                records.append(json.loads(line))
        return records


# =============================================================================
# 3. LoRA Configuration
# =============================================================================

@dataclass
class LoRAConfig:
    """Configuration for LoRA fine-tuning."""

    # Base model
    base_model: str = "meta-llama/Llama-3.2-3B-Instruct"

    # LoRA hyperparameters
    r: int = 16               # rank (lower = fewer params, less expressive)
    lora_alpha: int = 32      # scaling factor (usually 2x r)
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )

    # Training
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation: int = 4   # effective batch = 4 * 4 = 16
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    max_seq_length: int = 2048

    # Memory
    use_4bit: bool = True             # quantise base model (saves ~75% VRAM)
    use_gradient_checkpointing: bool = True

    # Output
    output_dir: str = "./lora_output"
    save_steps: int = 100
    eval_steps: int = 100
    logging_steps: int = 10

    def trainable_params_estimate(self) -> int:
        """Rough estimate of trainable parameters added by LoRA."""
        # Each target module adds 2 matrices of size (hidden * r)
        hidden = 4096  # approx for 7B
        return len(self.target_modules) * 2 * hidden * self.r


# LoRA configs for common use cases
LORA_CONFIGS = {
    "minimal": LoRAConfig(r=4,  lora_alpha=8,  num_epochs=1, batch_size=2),
    "balanced": LoRAConfig(r=16, lora_alpha=32, num_epochs=3, batch_size=4),
    "quality":  LoRAConfig(r=64, lora_alpha=128, num_epochs=5, batch_size=2, gradient_accumulation=8),
}


# =============================================================================
# 4. Fine-Tuning Trainer
# =============================================================================

class AgentLoRATrainer:
    """
    Fine-tune a local LLM for agent tasks using LoRA + SFT.

    Requirements:
        pip install peft trl transformers torch accelerate bitsandbytes datasets

    VRAM requirements:
        3B model + 4-bit quantization:   ~6 GB
        7B model + 4-bit quantization:  ~10 GB
        13B model + 4-bit quantization: ~16 GB
    """

    def __init__(self, config: LoRAConfig = None):
        self.config = config or LoRAConfig()
        self._check_dependencies()

    @staticmethod
    def _check_dependencies():
        missing = []
        for pkg in ["peft", "trl", "transformers", "torch", "accelerate", "bitsandbytes"]:
            try:
                __import__(pkg)
            except ImportError:
                missing.append(pkg)
        if missing:
            raise ImportError(f"Install missing packages: pip install {' '.join(missing)}")

    def setup_model(self):
        """Load base model with 4-bit quantization and attach LoRA adapters."""
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        import torch

        print(f"Loading base model: {self.config.base_model}")

        # 4-bit quantization
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=self.config.use_4bit,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ) if self.config.use_4bit else None

        tokenizer = AutoTokenizer.from_pretrained(self.config.base_model)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )

        if self.config.use_4bit:
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=self.config.use_gradient_checkpointing
            )

        # Attach LoRA adapters
        lora_config = LoraConfig(
            r=self.config.r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in model.parameters())
        print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

        return model, tokenizer

    def train(self, dataset, model=None, tokenizer=None):
        """Run supervised fine-tuning with TRL's SFTTrainer."""
        from trl import SFTTrainer, SFTConfig
        from transformers import TrainingArguments

        if model is None or tokenizer is None:
            model, tokenizer = self.setup_model()

        training_args = SFTConfig(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation,
            learning_rate=self.config.learning_rate,
            warmup_ratio=self.config.warmup_ratio,
            lr_scheduler_type="cosine",
            save_steps=self.config.save_steps,
            eval_steps=self.config.eval_steps,
            logging_steps=self.config.logging_steps,
            fp16=True,
            report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none",
            max_seq_length=self.config.max_seq_length,
        )

        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            args=training_args,
        )

        print("Starting fine-tuning...")
        trainer.train()

        # Save final adapter
        model.save_pretrained(f"{self.config.output_dir}/final")
        tokenizer.save_pretrained(f"{self.config.output_dir}/final")
        print(f"Saved to: {self.config.output_dir}/final")

        return trainer

    def merge_and_save(self, adapter_path: str, output_path: str):
        """Merge LoRA weights into base model for deployment."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        print("Merging LoRA adapter into base model...")
        tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        base = AutoModelForCausalLM.from_pretrained(
            self.config.base_model, device_map="auto", trust_remote_code=True
        )
        merged = PeftModel.from_pretrained(base, adapter_path)
        merged = merged.merge_and_unload()
        merged.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)
        print(f"Merged model saved to: {output_path}")


# =============================================================================
# 5. Evaluation
# =============================================================================

@dataclass
class EvalResult:
    example_id: int
    query: str
    expected: str
    actual: str
    correct_format: bool
    answer_match: float    # 0-1 token overlap score


def evaluate_agent_model(
    model_path: str,
    test_examples: List[AgentTrainingExample],
) -> List[EvalResult]:
    """
    Evaluate a fine-tuned model on test examples.
    Checks: JSON format adherence, answer quality.
    """
    results = []

    try:
        from transformers import pipeline
        pipe = pipeline("text-generation", model=model_path, device_map="auto")
    except ImportError:
        print("Install transformers to evaluate locally")
        return results

    for i, ex in enumerate(test_examples):
        conversation = ex.to_conversation()
        # Feed all but last assistant turn, let model complete
        prompt = pipe.tokenizer.apply_chat_template(
            conversation[:-1], tokenize=False, add_generation_prompt=True
        )
        output = pipe(prompt, max_new_tokens=256, temperature=0.1)[0]["generated_text"]

        # Check format
        correct_format = False
        try:
            data = json.loads(output.split("</s>")[-1].strip())
            correct_format = "action" in data and "thought" in data
        except Exception:
            pass

        # Answer quality (token overlap)
        expected_words = set(ex.final_answer.lower().split())
        actual_words = set(output.lower().split())
        overlap = len(expected_words & actual_words) / max(len(expected_words), 1)

        results.append(EvalResult(
            example_id=i,
            query=ex.instruction,
            expected=ex.final_answer,
            actual=output[-200:],
            correct_format=correct_format,
            answer_match=overlap,
        ))

    return results


def print_eval_summary(results: List[EvalResult]):
    """Print a summary of evaluation results."""
    if not results:
        print("No results to show.")
        return

    format_rate = sum(1 for r in results if r.correct_format) / len(results)
    avg_match   = sum(r.answer_match for r in results) / len(results)

    print(f"\nEvaluation Summary ({len(results)} examples)")
    print(f"  JSON format adherence: {format_rate:.0%}")
    print(f"  Answer token overlap:  {avg_match:.0%}")

    for r in results:
        fmt = "✅" if r.correct_format else "❌"
        print(f"  [{fmt}] Q: {r.query[:40]:<40} match={r.answer_match:.0%}")


# =============================================================================
# 6. Quick-Start Script
# =============================================================================

QUICK_START_SCRIPT = '''#!/usr/bin/env python
"""
Quick-start: Fine-tune Llama 3.2 3B for agent tasks.
Runs on Google Colab (free T4 GPU) or any GPU with 8GB+ VRAM.

Runtime: ~30 minutes on T4, ~10 minutes on A100
"""
from lora_fine_tuning import (
    SAMPLE_TRAINING_EXAMPLES, LoRAConfig, AgentLoRATrainer,
    prepare_dataset, load_dataset_from_jsonl, evaluate_agent_model
)

# 1. Prepare dataset
prepare_dataset(SAMPLE_TRAINING_EXAMPLES, "train.jsonl")
dataset = load_dataset_from_jsonl("train.jsonl")

# 2. Configure LoRA
config = LoRAConfig(
    base_model="meta-llama/Llama-3.2-3B-Instruct",   # small = fast
    r=16,
    lora_alpha=32,
    num_epochs=3,
    batch_size=2,
    gradient_accumulation=8,
    use_4bit=True,           # required for T4 GPU
    output_dir="./my_agent",
)

# 3. Train
trainer = AgentLoRATrainer(config)
trainer.train(dataset)

# 4. Evaluate
results = evaluate_agent_model("./my_agent/final", SAMPLE_TRAINING_EXAMPLES)

# 5. Optionally merge into single model for deployment
# trainer.merge_and_save("./my_agent/final", "./my_agent_merged")

# 6. Use with Ollama (after merging):
#    ollama create my-agent -f Modelfile
#    ollama run my-agent
'''


# =============================================================================
# 7. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("LORA FINE-TUNING FOR AGENT TASKS")
    print("=" * 60)

    print("""
WHY FINE-TUNE?
  • Standard models: ~60% JSON format adherence for ReAct
  • Fine-tuned (1K examples): ~95% format adherence
  • Domain accuracy: +20-40% on your specific tasks
  • Cost: fine-tuned small model often beats larger base model

LORA ADVANTAGES OVER FULL FINE-TUNING:
  • Only 0.1-1% of parameters are trained (fast, cheap)
  • Base model weights unchanged (easy to revert)
  • Multiple LoRA adapters can share one base model
  • Adapters are small (few MB vs GB for full model)

VRAM REQUIREMENTS WITH 4-BIT:
  Model      VRAM for Training
  3B         ~6 GB   (Google Colab T4 free)
  7B        ~10 GB   (Colab T4 paid, A10G)
  13B       ~16 GB   (A100 on RunPod ~$1/hr)
    """)

    print("\n📌 SAMPLE TRAINING DATA:")
    print("-" * 50)
    for i, ex in enumerate(SAMPLE_TRAINING_EXAMPLES):
        print(f"\n  Example {i+1}: {ex.instruction}")
        print(f"  Steps: {len(ex.trajectory)} tool calls")
        print(f"  Answer: {ex.final_answer[:70]}")

    print("\n📌 DATASET PREPARATION:")
    print("-" * 50)
    path = "./demo_train.jsonl"
    n = prepare_dataset(SAMPLE_TRAINING_EXAMPLES, path)
    print(f"  Wrote {n} training examples to {path}")

    # Show one formatted example
    ex = SAMPLE_TRAINING_EXAMPLES[0]
    conv = ex.to_conversation()
    print(f"\n  Formatted conversation ({len(conv)} turns):")
    for msg in conv:
        role = msg["role"].upper()
        content = msg["content"][:80].replace("\n", " ")
        print(f"    [{role}] {content}")

    print("\n📌 LORA CONFIGS:")
    print("-" * 50)
    for name, cfg in LORA_CONFIGS.items():
        est = cfg.trainable_params_estimate()
        print(f"  {name:<10} r={cfg.r:<4} epochs={cfg.num_epochs} trainable≈{est/1e6:.1f}M params")

    print("\n📌 TRAINING COMMAND:")
    print("-" * 50)
    print("""
  # 1. Install dependencies
  pip install peft trl transformers torch accelerate bitsandbytes datasets

  # 2. Run training
  python lora_fine_tuning.py

  # Or use the quick-start script:
  python quick_start_finetune.py

  # 3. Convert to Ollama (after merging)
  # Create Modelfile:
  #   FROM ./my_agent_merged
  #   SYSTEM "You are a helpful agent..."
  # ollama create my-agent -f Modelfile
  # ollama run my-agent
    """)

    # Save quick-start script
    with open("quick_start_finetune.py", "w") as f:
        f.write(QUICK_START_SCRIPT)
    print("  Saved: quick_start_finetune.py")


if __name__ == "__main__":
    main()
