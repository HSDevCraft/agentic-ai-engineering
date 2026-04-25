# The ReAct Agent: Deep Dive

## What is ReAct?

ReAct (Reasoning + Acting) is a prompting framework published by Yao et al. (2022) that interleaves chain-of-thought reasoning with action execution. It was the first paper to show that LLMs can solve complex, multi-step tasks by alternating between thinking and doing.

The key insight: **making the reasoning visible improves both quality and debuggability**.

---

## 1. The ReAct Format

The model is trained/prompted to produce output in a structured format:

```
Thought: [The agent's reasoning about what to do next]
Action: [tool_name]
Action Input: [arguments to the tool]
Observation: [result of the tool call]
... (repeat)
Thought: I now know the final answer
Final Answer: [the complete answer to the user's question]
```

**Example trace:**
```
Question: What is the population of the capital of France, and is it larger than New York?

Thought: I need to find two things: the capital of France and its population, 
         then compare to New York's population. Let me start with the capital.

Action: search
Action Input: "capital of France"
Observation: Paris is the capital of France.

Thought: Now I need Paris's population.

Action: search
Action Input: "population of Paris 2024"
Observation: The population of Paris is approximately 2.1 million (city proper), 
             or 12 million in the greater metropolitan area.

Thought: Now I need New York's population for comparison.

Action: search
Action Input: "population of New York City 2024"
Observation: New York City has a population of approximately 8.3 million.

Thought: I have all the information. 
         Paris city (2.1M) is smaller than New York (8.3M).
         But Paris metro (12M) is larger than New York (8.3M).
         I should present both comparisons.

Final Answer: The capital of France is Paris. Its city proper population 
              (~2.1M) is smaller than New York City (~8.3M). However, 
              the Greater Paris metropolitan area (~12M) is larger than NYC.
```

---

## 2. Why Visible Reasoning Works

### Without explicit reasoning (direct action):
```
Question: Is it safe to take ibuprofen with my current prescription?
Action: search("ibuprofen interactions")
Final Answer: Generally safe with minor side effects.
```
The agent might miss checking which specific prescription the user has.

### With explicit reasoning (ReAct):
```
Thought: I don't know what prescription the user is taking. I should ask,
         or look at the conversation history to see if they mentioned it.
Thought: They mentioned they take warfarin in message 3.
Action: search("ibuprofen warfarin interaction")
Observation: Ibuprofen significantly increases bleeding risk when combined with warfarin.
Thought: This is a dangerous combination. I must warn the user clearly.
Final Answer: WARNING: Ibuprofen (NSAIDs) can significantly increase bleeding risk 
              when taken with warfarin. Please consult your doctor before taking ibuprofen.
```

The visible reasoning step forced the agent to consider context it would have otherwise missed.

---

## 3. Implementing ReAct from Scratch

### The Prompt Template

```python
REACT_SYSTEM_PROMPT = """You are a helpful assistant that solves problems step by step.

You have access to the following tools:
{tool_descriptions}

Use this EXACT format:

Thought: [reason about what to do]
Action: [tool name from list above]
Action Input: [the input for the tool]
Observation: [result will be filled in here]

Repeat Thought/Action/Observation as needed.
When you have the final answer:

Thought: I now have enough information to answer
Final Answer: [your complete answer]

Begin!

Question: {question}
{agent_scratchpad}"""
```

### The Parser

The model's output must be parsed to extract the action and arguments:

```python
import re

def parse_react_output(text: str) -> dict:
    """
    Parse ReAct format output to extract:
    - thought: the reasoning text
    - action: tool name to call
    - action_input: arguments for the tool
    - final_answer: if the agent is done
    """
    # Check for final answer
    final_match = re.search(r"Final Answer:\s*(.*)", text, re.DOTALL)
    if final_match:
        return {
            "type": "finish",
            "answer": final_match.group(1).strip()
        }
    
    # Extract action
    action_match = re.search(r"Action:\s*(.+?)(?:\n|$)", text)
    input_match = re.search(r"Action Input:\s*(.*?)(?:\nObservation:|$)", text, re.DOTALL)
    thought_match = re.search(r"Thought:\s*(.*?)(?:\nAction:|$)", text, re.DOTALL)
    
    if action_match and input_match:
        return {
            "type": "tool_call",
            "thought": thought_match.group(1).strip() if thought_match else "",
            "action": action_match.group(1).strip(),
            "action_input": input_match.group(1).strip()
        }
    
    # Malformed output
    return {"type": "error", "raw": text}
```

### The Execution Loop

```python
def run_react_agent(question: str, tools: dict, max_steps: int = 10) -> str:
    scratchpad = ""
    
    for step in range(max_steps):
        # Build prompt with current scratchpad
        prompt = REACT_SYSTEM_PROMPT.format(
            tool_descriptions=format_tools(tools),
            question=question,
            agent_scratchpad=scratchpad
        )
        
        # Get LLM response
        response = llm.complete(prompt, stop=["Observation:"])
        
        # Parse the response
        parsed = parse_react_output(response)
        
        if parsed["type"] == "finish":
            return parsed["answer"]
        
        elif parsed["type"] == "tool_call":
            # Execute the tool
            tool_fn = tools.get(parsed["action"])
            if tool_fn is None:
                observation = f"Error: Unknown tool '{parsed['action']}'. Available: {list(tools.keys())}"
            else:
                try:
                    observation = str(tool_fn(parsed["action_input"]))
                except Exception as e:
                    observation = f"Tool error: {str(e)}"
            
            # Append to scratchpad
            scratchpad += f"{response}\nObservation: {observation}\n"
        
        elif parsed["type"] == "error":
            scratchpad += f"{response}\nObservation: Could not parse output. Please use the exact format.\n"
    
    return "Maximum steps reached without finding answer."
```

---

## 4. ReAct vs Modern Function Calling

### ReAct (original, text-based)
- Uses prompt engineering to produce structured text
- Works with any model (doesn't need native function calling support)
- Parsing is fragile — model may not follow format exactly
- Observation is embedded in the prompt text

### Modern Function Calling (GPT-4, Claude 3, Gemini)
- Model natively outputs structured JSON tool calls
- No string parsing needed
- More reliable and faster
- Supports parallel tool calls
- Better schema validation

```
ReAct format:
  "Action: web_search\nAction Input: Python tutorial"

Function calling format:
  {"type": "function", "function": {"name": "web_search", 
   "arguments": "{\"query\": \"Python tutorial\"}"}}
```

**Should you still use ReAct?**
- For models without native function calling: yes
- For custom tool-call formats: yes
- For fine-tuning on tool use: useful as training format
- For production with GPT-4/Claude: use native function calling

---

## 5. ReAct Failure Modes and Fixes

### Thought Loop
Agent keeps generating the same thought without taking action.

```
Thought: I need to search for the population
Thought: I need to search for the population  ← loop!
Thought: I need to search for the population
```

**Fix:** Detect repeated thoughts. If the last 2 thoughts are identical, inject: `"You seem to be repeating yourself. Please take an action."`

### Hallucinated Tool Names
```
Action: google_search  ← doesn't exist
Action: web_search     ← this exists
```

**Fix:** Include available tool names in the stop condition check. If action name not in tools dict, return error observation.

### Premature Final Answer
```
Thought: I think the answer is 42
Final Answer: 42
(without actually searching for the answer)
```

**Fix:** Use a verification step: "Before giving your Final Answer, confirm you have used at least one tool."

### Infinite Observation Loop
Tool returns error → agent retries → same error → infinite loop

**Fix:** Track tool call history. If same tool called with same args 3× and still failing, stop and report failure.

---

## 6. Optimising ReAct Performance

### Reduce Token Usage
```
EXPENSIVE:
  Include full tool descriptions every step
  → Each step uses 500+ tokens for tool docs

EFFICIENT:
  Include tool descriptions once in system prompt
  Use abbreviated tool names in scratchpad
  → 200+ tokens saved per step
```

### Compress the Scratchpad
For long agents (10+ steps), the scratchpad itself fills the context window.

```python
def compress_scratchpad(scratchpad: str, max_length: int = 3000) -> str:
    if len(scratchpad) <= max_length:
        return scratchpad
    
    # Keep all observations (tool results), summarise thoughts
    lines = scratchpad.split('\n')
    observations = [l for l in lines if l.startswith('Observation:')]
    
    summary = llm.summarise(scratchpad[:max_length])
    recent = '\n'.join(observations[-4:])  # Keep last 4 observations verbatim
    
    return f"[Previous steps summary]: {summary}\n\nRecent observations:\n{recent}"
```

---

## 7. Interview Questions

**Q: How is ReAct different from simple chain-of-thought prompting?**
A: Chain-of-thought is purely internal — the model reasons but cannot take actions in the world. ReAct extends CoT by interleaving reasoning with actual tool calls. After each action, the agent incorporates the real observation (tool result) into its next reasoning step. This grounds the reasoning in reality rather than the model's parametric knowledge.

**Q: What are the advantages of making reasoning explicit?**
A: (1) Debugging: you can see exactly why the agent took each action; (2) Intervention: you can detect wrong reasoning early and correct it; (3) Trust: visible reasoning helps users verify the agent's logic; (4) Quality: externalising reasoning reduces errors because the model can check its own logic step by step.

**Q: When would you prefer ReAct over native function calling?**
A: When working with models that don't natively support function calling (open-source models, older APIs), when you need the reasoning traces as training data for fine-tuning, or when the task requires very explicit multi-step reasoning where you want full visibility into each reasoning step for auditing or compliance purposes.
