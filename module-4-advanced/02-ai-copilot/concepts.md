# AI Copilot Architecture

## What is an AI Copilot?

An AI Copilot is an agent embedded in a developer's workflow that provides contextual, intelligent assistance — not just answering questions, but actively helping with tasks within the user's current work context.

```
CHATBOT vs COPILOT:
────────────────────────────────────────────────────────────────
Chatbot:                          Copilot:
  User: "Explain decorators"        User: [working in code editor]
  Bot: "A decorator is a..."        Copilot sees: function missing docstring
                                    Copilot suggests: "Add docstring?"
                                    User clicks: "Add"
                                    Copilot generates: contextually appropriate docstring
                                    Copilot validates: no syntax errors introduced
────────────────────────────────────────────────────────────────
```

The copilot has **context** (the file being edited), **agency** (can make changes), and **proactivity** (initiates suggestions).

---

## 1. Copilot Architecture Layers

```
┌─────────────────────────────────────────────────────────────┐
│                    CONTEXT COLLECTION                        │
│  • Current file content          • Cursor position          │
│  • Open files (project context)  • Recent edits             │
│  • Test results / errors         • Git history              │
│  • Language/framework detection  • User preferences         │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    INTENT CLASSIFICATION                     │
│  "What does the user need right now?"                       │
│  • Completion (finish what they're typing)                  │
│  • Review (check for issues in selection)                   │
│  • Refactor (improve code structure)                        │
│  • Explain (understand unfamiliar code)                     │
│  • Generate tests (given a function)                        │
│  • Fix bug (given an error message)                         │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                  CONTEXT ASSEMBLY                            │
│  Build optimal prompt with right context for the task:      │
│  - Code completion: current file + cursor context           │
│  - Review: selected code + language conventions             │
│  - Test generation: function + existing test patterns       │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    LLM CALL                                  │
│  Model selection by task:                                   │
│  • Quick completion: GPT-4o-mini (~200ms)                   │
│  • Deep review: GPT-4o (~2s)                                │
│  • Code generation: Claude 3.5 Sonnet (best at code)        │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                  OUTPUT VALIDATION                           │
│  • Syntax validation (AST parsing)                          │
│  • Security scan (detect vulnerabilities introduced)        │
│  • Diff generation (show what changed)                      │
│  • Test run (verify suggestion passes existing tests)       │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Context Window Management for Copilots

A copilot's most critical challenge is fitting relevant context in the window efficiently.

### Context Priority Ordering

```
HIGHEST PRIORITY (always include):
  1. Current file at cursor position (±200 lines around cursor)
  2. Error message / test failure output
  3. Function/class being worked on

MEDIUM PRIORITY (include if space allows):
  4. Related files in same directory
  5. Imports (understand dependencies)
  6. Type definitions used in current code

LOWER PRIORITY (summarise or omit):
  7. Full file content (truncate, keep relevant parts)
  8. Other open files
  9. Project README
```

### Dynamic Context Building

```python
def build_context(
    current_file: str,
    cursor_line: int,
    task_type: str,
    token_budget: int = 4000
) -> str:
    context_parts = []
    remaining_budget = token_budget
    
    # Always include: code around cursor (window: ±100 lines)
    start = max(0, cursor_line - 100)
    end = min(len(current_file.split('\n')), cursor_line + 100)
    cursor_context = '\n'.join(current_file.split('\n')[start:end])
    cursor_tokens = count_tokens(cursor_context)
    context_parts.append(cursor_context)
    remaining_budget -= cursor_tokens
    
    # Task-specific additions
    if task_type == "test_generation" and remaining_budget > 500:
        # Add existing test patterns as examples
        test_examples = get_existing_test_patterns()[:remaining_budget // 4]
        context_parts.append(f"\n# Existing test patterns:\n{test_examples}")
    
    elif task_type == "review" and remaining_budget > 1000:
        # Add language style guidelines
        guidelines = get_style_guidelines(detect_language(current_file))
        context_parts.append(f"\n# Style guidelines:\n{guidelines}")
    
    return "\n".join(context_parts)
```

---

## 3. Copilot Features Deep Dive

### 3.1 Code Completion

```python
def generate_completion(
    prefix: str,
    suffix: str,
    language: str,
    max_tokens: int = 100
) -> str:
    """
    Generate code to fill the gap between prefix and suffix.
    This is "fill-in-the-middle" (FIM) generation.
    """
    prompt = f"""<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>"""
    
    completion = llm.complete(
        prompt,
        max_tokens=max_tokens,
        temperature=0.2,   # Low temperature for predictable code
        stop=["\n\n", "def ", "class "],  # Stop at logical boundaries
    )
    
    # Validate: does it parse?
    if language == "python":
        full_code = prefix + completion + suffix
        try:
            ast.parse(full_code)
            return completion
        except SyntaxError:
            return ""  # Don't suggest invalid code
    
    return completion
```

### 3.2 Code Review

```python
REVIEW_PROMPT = """You are a senior {language} engineer performing a code review.

Review this code for:
1. BUGS: Logic errors, off-by-one errors, null/None handling
2. SECURITY: SQL injection, XSS, hardcoded secrets, insecure deserialization
3. PERFORMANCE: N+1 queries, unnecessary loops, memory leaks
4. READABILITY: Naming, structure, documentation
5. BEST PRACTICES: Language idioms, design patterns

Code to review:
```{language}
{code}
```

Format findings as:
[SEVERITY] TYPE: Description
  Line: X
  Suggestion: How to fix

Severity levels: CRITICAL / HIGH / MEDIUM / LOW / INFO"""

def review_code(code: str, language: str) -> ReviewResult:
    findings_text = llm.complete(
        REVIEW_PROMPT.format(language=language, code=code),
        temperature=0.1
    )
    
    findings = parse_review_findings(findings_text)
    
    return ReviewResult(
        findings=findings,
        critical_count=sum(1 for f in findings if f.severity == "CRITICAL"),
        overall_assessment="approve" if not any(f.severity in ("CRITICAL", "HIGH") for f in findings) else "changes_requested"
    )
```

### 3.3 Test Generation

```python
TEST_GENERATION_PROMPT = """Generate comprehensive unit tests for this {language} function.

Function to test:
```{language}
{function_code}
```

Existing test file (for style reference):
```{language}
{existing_tests}
```

Generate tests covering:
1. Happy path (normal expected input/output)
2. Edge cases (empty input, boundary values, None/null)
3. Error cases (invalid input, exceptions that should be raised)
4. Type variations (if applicable)

Use the same testing framework and style as the existing tests.
Each test must have a clear docstring explaining what it tests."""

def generate_tests(function_code: str, existing_tests: str, language: str) -> str:
    tests = llm.complete(
        TEST_GENERATION_PROMPT.format(
            language=language,
            function_code=function_code,
            existing_tests=existing_tests[:1000]
        ),
        temperature=0.3
    )
    
    # Validate: do tests parse and import correctly?
    if validate_test_syntax(tests, language):
        return tests
    else:
        # Try to fix syntax errors
        return fix_test_syntax(tests)
```

---

## 4. Streaming for Copilots

Copilot suggestions should appear progressively — users shouldn't wait 3 seconds for a suggestion to appear all at once.

```python
async def stream_suggestion(
    request: CopilotRequest,
    websocket: WebSocket
):
    async with llm.stream(
        prompt=build_context(request),
        max_tokens=request.max_tokens
    ) as stream:
        buffer = ""
        
        async for chunk in stream:
            buffer += chunk.text
            
            # Validate partial output periodically
            if len(buffer) % 50 == 0:
                if not is_valid_partial_code(buffer):
                    # Stop streaming if code becomes invalid
                    break
            
            # Send chunk to client
            await websocket.send_json({
                "type": "suggestion_chunk",
                "content": chunk.text,
                "is_final": chunk.finish_reason is not None
            })
        
        # Send final validation
        await websocket.send_json({
            "type": "suggestion_complete",
            "valid": validate_code_syntax(buffer),
            "full_content": buffer
        })
```

---

## 5. Learning from User Feedback

A copilot improves by learning which suggestions users accept vs reject:

```python
@dataclass
class CopilotFeedback:
    suggestion_id: str
    action: str  # "accepted", "rejected", "modified"
    original: str
    final: str   # What user actually used (may differ from suggestion)
    context: dict
    timestamp: datetime

class CopilotLearner:
    def record_feedback(self, feedback: CopilotFeedback):
        """Record what happened to a suggestion."""
        self.db.insert(feedback)
        
        # Update acceptance rate metrics
        self.metrics.record(
            task_type=feedback.context.get("task_type"),
            accepted=feedback.action == "accepted",
            model=feedback.context.get("model")
        )
    
    def get_acceptance_rate(self, task_type: str, last_n_days: int = 7) -> float:
        """Get suggestion acceptance rate for a task type."""
        records = self.db.query(
            task_type=task_type,
            since=datetime.now() - timedelta(days=last_n_days)
        )
        return sum(1 for r in records if r.action == "accepted") / len(records)
```

---

## 6. Copilot Performance Targets

```
Response time targets:
  Inline completion:     < 500ms  (user notices > 500ms)
  Code review:           < 5s     (acceptable wait for full analysis)
  Test generation:       < 10s    (user expects more time)
  Documentation:         < 8s

Quality targets:
  Acceptance rate:       > 30%    (industry benchmark: GitHub Copilot ~30%)
  Suggestion accuracy:   > 90%    (code that compiles/runs correctly)
  Security issues found: > 80%    (vs manual review)
```

---

## 7. Interview Questions

**Q: How do you build context for a code completion copilot?**
A: Prioritise: (1) code surrounding the cursor (±100 lines); (2) current function/class; (3) imports and type hints; (4) related files in the same directory. Use fill-in-the-middle prompting (prefix + suffix → middle) rather than completion-only. Apply a dynamic budget: always include the cursor context, then add lower-priority context as space allows.

**Q: What validation should you do before showing a code suggestion to the user?**
A: At minimum: syntax validation (AST parse), security scan (detect obvious vulnerabilities like hardcoded secrets or SQL injection patterns introduced by the suggestion), and optionally running existing tests against the suggestion. Don't show syntactically invalid suggestions.

**Q: How do you measure the quality of a copilot?**
A: Primary metric: suggestion acceptance rate (what % of suggestions the user accepts without modification). Secondary: edit distance (how much the user modifies accepted suggestions — lower is better), time-to-complete (does the copilot reduce task time?), and bug escape rate (are suggestions introducing bugs that get caught later?).
