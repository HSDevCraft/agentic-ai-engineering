# HuggingFace Transformers & Agents

## The HuggingFace Ecosystem

HuggingFace is the GitHub of AI models — a platform hosting 500,000+ models, datasets, and spaces. For agents, the key components are:

```
huggingface_hub      → Download and manage models
transformers         → Load and run models locally
accelerate           → Multi-GPU, mixed-precision training/inference
bitsandbytes         → 4-bit/8-bit quantisation for memory efficiency
smolagents           → HuggingFace's lightweight agent framework
inference API        → Cloud inference without local hardware
```

---

## 1. Model Loading and Quantisation

### Basic Loading

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    torch_dtype=torch.float16,   # Half precision (saves 50% memory)
    device_map="auto"            # Automatically spread across available GPUs
)
```

### 4-bit Quantisation (QLoRA)

Load large models on consumer hardware:

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                        # 4-bit quantisation
    bnb_4bit_quant_type="nf4",               # Normal float 4-bit (best quality)
    bnb_4bit_compute_dtype=torch.float16,    # Compute in float16
    bnb_4bit_use_double_quant=True           # Quantise the quantisation (saves more memory)
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-70B-Instruct",
    quantization_config=bnb_config,
    device_map="auto"
)
# 70B model in ~35GB instead of ~140GB
```

### Memory Requirements by Quantisation

```
70B Parameters:
  FP32 (full):     ~280GB
  FP16 (half):     ~140GB  
  INT8 (8-bit):    ~70GB
  INT4 (4-bit):    ~35GB  ← consumer GPU territory
  GPTQ/AWQ:        ~20GB  (with quality-preserving quantisation methods)
```

---

## 2. The Pipeline API

Hugging Face `pipeline` is the simplest way to run inference:

```python
from transformers import pipeline

# Text generation
generator = pipeline(
    "text-generation",
    model="meta-llama/Llama-3.1-8B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto"
)

response = generator(
    "What is Python?",
    max_new_tokens=200,
    temperature=0.7,
    do_sample=True,
    pad_token_id=generator.tokenizer.eos_token_id
)

print(response[0]["generated_text"])
```

### Chat Template (Critical for Instruction-Tuned Models)

Instruction-tuned models expect a specific format. Always use `apply_chat_template`:

```python
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain Python decorators."}
]

# Apply model-specific chat format
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True  # Adds the start-of-response marker
)

# Now tokenize and generate
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
output = model.generate(**inputs, max_new_tokens=500)

# Decode only the new tokens (not the prompt)
new_tokens = output[0][inputs["input_ids"].shape[1]:]
response = tokenizer.decode(new_tokens, skip_special_tokens=True)
```

---

## 3. SmolAgents: HuggingFace's Agent Framework

SmolAgents is HuggingFace's lightweight, model-agnostic agent framework.

### Core Concepts

```python
from smolagents import CodeAgent, HfApiModel, tool

# Define a tool using the @tool decorator
@tool
def search_wikipedia(query: str) -> str:
    """Search Wikipedia for information about a topic.
    
    Args:
        query: The search term to look up
    
    Returns:
        Wikipedia summary of the topic
    """
    import wikipedia
    try:
        page = wikipedia.summary(query, sentences=3)
        return page
    except wikipedia.DisambiguationError as e:
        return f"Disambiguation: {e.options[:3]}"
    except wikipedia.PageError:
        return f"No Wikipedia page found for '{query}'"

# Create agent
model = HfApiModel("meta-llama/Llama-3.1-70B-Instruct")
agent = CodeAgent(
    tools=[search_wikipedia],
    model=model,
    max_steps=10
)

result = agent.run("What is the population of the capital of France?")
```

### Agent Types in SmolAgents

```python
# CodeAgent: Writes Python code to solve tasks
# Best for: Complex reasoning, data analysis, multi-step calculations
from smolagents import CodeAgent

code_agent = CodeAgent(tools=my_tools, model=model)

# ToolCallingAgent: Uses traditional function calling
# Best for: Straightforward tool use, simpler tasks
from smolagents import ToolCallingAgent

tool_agent = ToolCallingAgent(tools=my_tools, model=model)
```

**Why CodeAgent is powerful:** Instead of calling one tool at a time, it writes Python code that can call multiple tools, use Python logic, process results, and loop — all in a single step.

---

## 4. HuggingFace Inference API

Run models in the cloud without local hardware, with a free tier:

```python
from huggingface_hub import InferenceClient

client = InferenceClient(
    model="meta-llama/Llama-3.1-70B-Instruct",
    token="hf_..."  # HuggingFace token
)

# Text generation
response = client.text_generation(
    "What is machine learning?",
    max_new_tokens=200,
    temperature=0.7,
    stream=False
)

# Chat completion (OpenAI-compatible)
response = client.chat_completion(
    messages=[{"role": "user", "content": "Explain transformers"}],
    model="meta-llama/Llama-3.1-70B-Instruct",
    max_tokens=200
)
```

---

## 5. Key Concepts: Tokenisation

Understanding tokenisation is critical for managing context windows.

```python
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

# Count tokens in text
text = "Hello, my name is Alice and I love Python programming."
tokens = tokenizer.encode(text)
print(f"Token count: {len(tokens)}")  # ~14 tokens

# See how text is split into tokens
print(tokenizer.tokenize(text))
# ['Hello', ',', 'Ġmy', 'Ġname', 'Ġis', 'ĠAlice', ...]
# Note: "Ġ" prefix means the token starts with a space

# Rules of thumb:
# English text: ~1 token per 4 characters
# Code: ~1 token per 3 characters (more special chars)
# Chinese: ~1 token per character
```

---

## 6. Choosing Between HuggingFace and Ollama

| Aspect | HuggingFace Transformers | Ollama |
|--------|--------------------------|--------|
| **Ease of use** | Complex setup | Very simple |
| **Customisation** | Full control (training, fine-tuning) | Limited (inference only) |
| **Quantisation** | bitsandbytes, GPTQ, AWQ | GGUF only |
| **Fine-tuning** | Full support (PEFT, LoRA) | Not supported |
| **Performance** | Raw PyTorch speed | Optimised GGUF (often faster) |
| **Deployment** | Production-ready with custom serving | Development-focused |
| **Best for** | Research, fine-tuning, custom deployment | Quick local testing |

---

## 7. Interview Questions

**Q: What is 4-bit quantisation and how does it affect model quality?**
A: 4-bit quantisation represents model weights using 4 bits instead of 32 bits (FP32) or 16 bits (FP16). This reduces model size by 8× vs FP16 while losing only 3-5% quality on most benchmarks. NF4 (Normal Float 4-bit) is the best quality variant, designed to match the distribution of model weights. The quality loss is acceptable for inference; fine-tuning typically uses higher precision.

**Q: Why use `apply_chat_template` instead of manually formatting messages?**
A: Instruction-tuned models are fine-tuned on specific conversation formats (special tokens, delimiters). Using the wrong format — even slightly wrong — can cause the model to perform poorly or ignore the system prompt. `apply_chat_template` reads the model's tokenizer config and applies the exact format the model was trained on, ensuring reliable behavior regardless of model.

**Q: What is SmolAgents' CodeAgent and why is it different from function calling?**
A: CodeAgent generates Python code as the action at each step, rather than calling one tool at a time. This allows it to call multiple tools, use Python logic (loops, conditionals, data manipulation), and process results within a single step. It's more powerful for complex tasks but requires a sandbox for safe code execution.
