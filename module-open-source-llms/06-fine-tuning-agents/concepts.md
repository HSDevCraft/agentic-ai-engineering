# Fine-Tuning LLMs for Agent Tasks

## Why Fine-Tune?

Base and instruction-tuned models are general-purpose. Fine-tuning adapts a model to your specific:
- **Domain vocabulary** (medical, legal, financial terms)
- **Task format** (your specific JSON schema, tool calling format)
- **Behaviour** (your company's tone, refusal policies)
- **Performance** on your specific benchmarks

```
GENERAL MODEL:                    FINE-TUNED MODEL:
──────────────────────────        ──────────────────────────────────
Knows everything broadly      →   Deep knowledge of your domain
Generic responses             →   Responses matching your style/format
May need detailed prompts     →   Understands your context with minimal prompting
Tool format may vary          →   Reliably uses YOUR tool calling format
8B model quality = generic    →   8B model quality = task-specific 70B quality
```

---

## 1. Full Fine-Tuning vs Parameter-Efficient Fine-Tuning

### Full Fine-Tuning

Updates ALL model weights. Maximum quality, maximum cost.

```
70B model: 70 billion parameters
Full fine-tuning: update all 70B parameters
Memory needed: ~280GB+ (for optimizer states, gradients, weights)
Hardware: 4-8× A100 80GB GPUs = $30-80/hour on cloud
Use case: Large organisations with data-specific requirements
```

### LoRA (Low-Rank Adaptation)

Trains only a small number of adapter parameters. 10-100× more efficient.

```
FULL FINE-TUNING:
  Modify weights W (N × M matrix)
  Parameters: N × M (billions)

LORA:
  Freeze W, add low-rank adapters:
  W' = W + BA where B is (N × r) and A is (r × M)
  r = rank (typically 8-64)
  Parameters: N×r + r×M << N×M
  
Example (Llama 3.1 8B):
  Attention layer: 4096 × 4096 = 16.7M parameters
  LoRA rank=16: 4096×16 + 16×4096 = 131K parameters (0.8% of original!)
  
Memory for 8B model with LoRA:
  Full fine-tune: ~80GB+ VRAM
  LoRA fine-tune: ~16GB VRAM (fits on single consumer GPU!)
```

### QLoRA (Quantised LoRA)

4-bit quantise the base model, train LoRA adapters in higher precision.

```
Memory for 70B model with QLoRA:
  Base model (4-bit): ~35GB
  LoRA adapters (FP16): ~2GB
  Optimizer states: ~4GB
  Total: ~41GB → fits on 2× A100 40GB!

Quality: QLoRA is within 1-2% of full fine-tuning
This is the most practical option for most use cases.
```

---

## 2. Training Data Design

The most critical factor in fine-tuning quality is training data quality.

### Data Format (Instruction-Following)

```json
{
  "instruction": "Extract all dates from the following text.",
  "input": "The meeting is on January 15th, and the deadline is February 3rd.",
  "output": "Dates found: ['January 15th', 'February 3rd']"
}
```

### Tool Calling Training Data

To fine-tune a model to reliably use a specific tool calling format:

```json
{
  "messages": [
    {"role": "system", "content": "You are an assistant with tools: [web_search, calculator]"},
    {"role": "user", "content": "What is 15% of $342?"},
    {"role": "assistant", "content": null,
     "tool_calls": [{"id": "call_1", "type": "function", 
                     "function": {"name": "calculator", "arguments": "{\"expression\": \"342 * 0.15\"}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "51.3"},
    {"role": "assistant", "content": "15% of $342 is $51.30."}
  ]
}
```

### Data Quality Rules

```
MINIMUM REQUIREMENTS:
  ✓ Consistent format throughout dataset
  ✓ No contradictory examples (don't say X in one example, ¬X in another)
  ✓ Diverse inputs (variety of phrasings, not just paraphrases)
  ✓ Accurate outputs (verified by domain expert)
  
GOOD DATA:
  ✓ 1,000-10,000 high-quality examples is sufficient for task adaptation
  ✓ Include edge cases and difficult examples (~20% of dataset)
  ✓ Include examples of what NOT to do (negative examples)
  ✓ Match the distribution of real production inputs
  
ANTI-PATTERNS:
  ✗ Synthetic data from GPT-4 without expert verification
  ✗ All examples with similar structure (model overfits format, not task)
  ✗ Imbalanced dataset (1000 examples of X, 10 of Y)
  ✗ Data with PII or proprietary information
```

---

## 3. LoRA Configuration

```python
from peft import LoraConfig, TaskType

lora_config = LoraConfig(
    r=16,                          # Rank: higher = more capacity, more parameters
    lora_alpha=32,                 # Scaling factor (usually 2× r)
    target_modules=[               # Which weight matrices to apply LoRA to
        "q_proj",                  # Query projection in attention
        "k_proj",                  # Key projection
        "v_proj",                  # Value projection
        "o_proj",                  # Output projection
        "gate_proj",               # MLP gate
        "up_proj",                 # MLP up projection
        "down_proj"                # MLP down projection
    ],
    lora_dropout=0.05,             # Dropout for regularisation
    bias="none",                   # Don't train biases
    task_type=TaskType.CAUSAL_LM   # Language model task
)

# Rule of thumb for rank selection:
# r=4:  Minimal adaptation, very few parameters, fast
# r=8:  Good default for most tasks
# r=16: Better for complex tasks or larger style changes
# r=64: Near full fine-tuning quality, high memory cost
```

---

## 4. Training Process

```python
from transformers import TrainingArguments
from trl import SFTTrainer

training_args = TrainingArguments(
    output_dir="./checkpoints",
    num_train_epochs=3,             # Number of passes over dataset
    per_device_train_batch_size=2,  # Samples per GPU per step
    gradient_accumulation_steps=8,  # Simulate larger batch: effective batch = 2×8=16
    
    learning_rate=2e-4,             # LoRA: 2e-4 to 3e-4 is typical
    weight_decay=0.001,             # L2 regularisation
    lr_scheduler_type="cosine",     # Cosine learning rate decay
    warmup_ratio=0.03,              # 3% of training for warmup
    
    # Memory optimisation
    fp16=True,                      # Mixed precision training
    gradient_checkpointing=True,    # Trade compute for memory (30% slower, 40% less VRAM)
    
    # Logging
    logging_steps=10,
    evaluation_strategy="steps",
    eval_steps=100,
    save_steps=200,
    
    # Regularisation
    max_grad_norm=0.3,              # Gradient clipping (prevent exploding gradients)
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    peft_config=lora_config,
    dataset_text_field="text",      # Column containing training text
    max_seq_length=2048             # Maximum sequence length
)

trainer.train()
trainer.save_model("./fine-tuned-model")
```

---

## 5. When to Fine-Tune vs When NOT to

```
FINE-TUNE WHEN:
  ✓ Prompt engineering hasn't reached required quality after extensive effort
  ✓ Very specific domain vocabulary or knowledge (legal, medical, proprietary)
  ✓ Need consistent output format that prompting can't reliably achieve
  ✓ Reducing inference cost: fine-tuned 8B can match 70B for narrow tasks
  ✓ Privacy: can't send data to cloud API
  
DO NOT FINE-TUNE WHEN:
  ✗ You haven't tried extensive prompt engineering first
  ✗ You have less than 500 high-quality training examples
  ✗ The task requires general knowledge (model may forget general capabilities)
  ✗ Your requirements change frequently (retraining is expensive)
  ✗ You don't have infrastructure to serve the fine-tuned model
  
TRY THESE FIRST:
  1. Few-shot prompting (3-5 examples in the prompt)
  2. Detailed system prompt with explicit format requirements
  3. Larger model (GPT-4o vs GPT-4o-mini)
  4. RAG (add domain knowledge through retrieval)
```

---

## 6. Evaluation: Did Fine-Tuning Help?

```python
EVALUATION METRICS:

For format compliance:
  json_parse_rate: % of outputs that are valid JSON
  schema_compliance: % that match your required schema
  tool_call_accuracy: % of tool calls with correct format

For task quality:
  ROUGE-L: text overlap with reference outputs
  BERTScore: semantic similarity to references
  task_specific_accuracy: domain-specific correctness metric

For generality (catastrophic forgetting check):
  run on MMLU or other general benchmarks
  compare to base model scores
  should not drop by more than 5%

PRACTICAL EVALUATION PROCESS:
  1. Split dataset: 80% train, 10% validation, 10% test
  2. Validate on validation set during training (watch for overfitting)
  3. Final evaluation on held-out test set
  4. A/B test against baseline (base model + best prompt) in production
```

---

## 7. Interview Questions

**Q: What is LoRA and how does it work?**
A: LoRA (Low-Rank Adaptation) adds pairs of small trainable matrices to each attention layer. Instead of updating the full weight matrix W, it learns a low-rank decomposition W + BA where B and A are much smaller. Because the rank r is small (typically 8-64), the number of trainable parameters is reduced by 100-10,000×, making fine-tuning feasible on consumer GPUs while achieving near full fine-tuning quality.

**Q: When would you fine-tune a model instead of using better prompts?**
A: When extensive prompt engineering has hit a ceiling — the task requires consistent output format the model doesn't follow reliably, domain-specific vocabulary the model doesn't understand, or behaviour changes that can't be described in a prompt. Also for cost reduction: a fine-tuned 8B model can match a 70B model for narrow tasks, reducing inference cost by 10×.

**Q: What causes catastrophic forgetting and how do you prevent it?**
A: Catastrophic forgetting occurs when fine-tuning overwrites general knowledge encoded in the base model's weights. Prevention: (1) LoRA only modifies adapter weights, not base weights, so forgetting is minimal; (2) include general-knowledge examples in training data (5-10%); (3) use conservative learning rates; (4) evaluate on general benchmarks (MMLU) throughout training and stop if general performance drops more than 5%.
