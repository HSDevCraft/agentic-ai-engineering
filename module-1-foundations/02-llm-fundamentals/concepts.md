# LLM Fundamentals for Agentic AI

## How LLMs Work (High-Level)

Large Language Models are neural networks trained on vast amounts of text data to predict the next token in a sequence. Understanding their mechanics helps you build better agents.

### Key Concepts

```
Input Text → Tokenization → Model Processing → Token Prediction → Output Text
```

## 1. Tokens and Tokenization

### What is a Token?
A token is a unit of text that the model processes. It can be:
- A whole word: "hello" = 1 token
- Part of a word: "understanding" = "under" + "standing" = 2 tokens
- A character: spaces, punctuation

### Token Limits
| Model | Context Window | Approximate Words |
|-------|---------------|-------------------|
| GPT-3.5-turbo | 16,385 tokens | ~12,000 words |
| GPT-4-turbo | 128,000 tokens | ~96,000 words |
| Claude 3 | 200,000 tokens | ~150,000 words |

### Why Tokens Matter for Agents
- **Cost:** You pay per token (input + output)
- **Context:** Everything must fit in the context window
- **Memory:** Conversation history consumes tokens
- **Tools:** Tool descriptions and responses use tokens

## 2. Temperature and Sampling

### Temperature
Controls randomness in output generation:

| Temperature | Behavior | Use Case |
|-------------|----------|----------|
| 0.0 | Deterministic, always picks most likely | Code generation, factual answers |
| 0.3-0.5 | Low randomness | Balanced tasks |
| 0.7-0.9 | Higher creativity | Creative writing |
| 1.0+ | Very random | Brainstorming |

### For Agents
- **Tool selection:** Use low temperature (0-0.3) for reliable tool calling
- **Reasoning:** Use low-medium temperature (0.3-0.5)
- **Creative tasks:** Use higher temperature (0.7-0.9)

## 3. Context Window

The context window is the "working memory" of the model - everything it can see at once.

```
┌─────────────────────────────────────────────────────────┐
│                    CONTEXT WINDOW                        │
├─────────────────────────────────────────────────────────┤
│ System Prompt (Agent instructions)          ~500 tokens │
│ Tool Definitions                          ~1000 tokens  │
│ Conversation History                      ~2000 tokens  │
│ Current User Query                         ~100 tokens  │
│ Retrieved Context (RAG)                   ~2000 tokens  │
│ ─────────────────────────────────────────────────────── │
│ Available for Response                    ~10000 tokens │
└─────────────────────────────────────────────────────────┘
```

### Context Management Strategies
1. **Sliding window:** Keep only recent N messages
2. **Summarization:** Compress old conversations
3. **Selective retrieval:** Only include relevant context
4. **Chunking:** Split large documents

## 4. Prompting Strategies

### System Prompts for Agents
```
You are [ROLE] with the following capabilities:
[CAPABILITIES]

Your available tools are:
[TOOL DEFINITIONS]

When responding:
1. [INSTRUCTION 1]
2. [INSTRUCTION 2]
3. [INSTRUCTION 3]

Constraints:
- [CONSTRAINT 1]
- [CONSTRAINT 2]
```

### Effective Prompting Principles

1. **Be Specific**
   - Bad: "Help me with code"
   - Good: "Debug this Python function that calculates factorial"

2. **Provide Examples (Few-Shot)**
   ```
   Example 1:
   Input: "What's the weather?"
   Action: search_weather(location="user_location")
   
   Example 2:
   Input: "Calculate 25% of 80"
   Action: calculate(expression="0.25 * 80")
   ```

3. **Structure Output**
   ```
   Always respond in this format:
   THOUGHT: [Your reasoning]
   ACTION: [Tool to use]
   OBSERVATION: [Result]
   ANSWER: [Final response]
   ```

4. **Set Constraints**
   ```
   Rules:
   - Never make up information
   - Always cite sources
   - Ask for clarification if unclear
   ```

## 5. Model Selection for Agents

| Task Type | Recommended Model | Reasoning |
|-----------|-------------------|-----------|
| Complex reasoning | GPT-4, Claude 3 Opus | Better planning |
| Fast responses | GPT-3.5, Claude 3 Haiku | Lower latency |
| Code generation | GPT-4, Claude 3 Sonnet | Better accuracy |
| Simple tool calling | GPT-3.5-turbo | Cost effective |

### Cost Optimization
```python
def select_model(task_complexity: str) -> str:
    """Route to appropriate model based on task."""
    if task_complexity == "simple":
        return "gpt-3.5-turbo"  # $0.0005/1K tokens
    elif task_complexity == "medium":
        return "gpt-4-turbo"    # $0.01/1K tokens
    else:
        return "gpt-4"          # Best reasoning
```

## 6. Common Pitfalls

### 1. Token Exhaustion
- **Problem:** Running out of context space
- **Solution:** Implement memory management

### 2. Hallucination
- **Problem:** LLM makes up facts
- **Solution:** Use RAG, verify with tools

### 3. Inconsistent Output
- **Problem:** Different responses for same input
- **Solution:** Lower temperature, structured outputs

### 4. Prompt Injection
- **Problem:** Users manipulating agent behavior
- **Solution:** Input validation, role separation

## Key Takeaways

1. **Tokens = Money:** Optimize token usage
2. **Temperature = Control:** Match to task requirements
3. **Context = Memory:** Manage it carefully
4. **Prompts = Instructions:** Be clear and structured
5. **Models = Trade-offs:** Balance cost, speed, quality
