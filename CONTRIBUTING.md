# Contributing to Agentic AI Engineering

Thank you for your interest in contributing! This guide will help you get started.

---

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How to Contribute](#how-to-contribute)
- [Development Setup](#development-setup)
- [Submitting Changes](#submitting-changes)
- [Style Guide](#style-guide)
- [Adding New Content](#adding-new-content)

---

## Code of Conduct

Be respectful and constructive. Harassment of any kind will not be tolerated.

---

## How to Contribute

### Reporting Bugs

1. Search [existing issues](../../issues) first
2. Open a new issue using the **Bug Report** template
3. Include: Python version, OS, error message, minimal reproduction

### Suggesting Improvements

1. Open an issue using the **Feature Request** template
2. Describe the improvement and its value to learners

### Fixing Typos / Improving Docs

For small fixes, open a PR directly. No issue needed.

### Adding New Examples or Modules

Please open an issue first to discuss the addition before writing code.

---

## Development Setup

```bash
# 1. Fork the repo on GitHub

# 2. Clone your fork
git clone https://github.com/YOUR_USERNAME/agentic-ai-engineering.git
cd agentic-ai-engineering

# 3. Create a virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Copy and configure environment
cp .env.example .env
# Edit .env with your API keys

# 6. Create a branch
git checkout -b feature/your-feature-name
```

---

## Submitting Changes

1. **Test your code** — all examples should run without errors
2. **Follow the style guide** (see below)
3. **Update documentation** if you change behaviour
4. **Write a clear commit message:**
   ```
   module-3: add LangGraph checkpoint example
   
   Adds a working example of state persistence using SQLite checkpointer.
   Fixes #42
   ```
5. **Open a Pull Request** against `main`
   - Fill in the PR template completely
   - Link the related issue

---

## Style Guide

### Python

- **Formatter:** `black` (line length 88)
- **Linter:** `ruff`
- **Type hints:** Required for function signatures
- **Docstrings:** Google style for public functions

```bash
# Format before committing
black .
ruff check . --fix
```

### Markdown

- Use ATX-style headings (`# H1`, `## H2`)
- One blank line between sections
- Code blocks must have a language tag (\`\`\`python)
- Keep lines under 120 characters

### File Naming

- Python files: `snake_case.py`
- Markdown files: `UPPER_CASE.md` for docs, `snake_case.md` for guides
- No spaces in file or folder names

---

## Adding New Content

### New Code Example

Place it in the appropriate module folder:
```
module-X-name/
└── XX-topic-name/
    ├── example.py       # Main implementation
    └── README.md        # Explanation (optional)
```

Requirements for code examples:
- Must be **self-contained** and runnable
- Must handle missing API keys gracefully (mock or skip)
- Must include a `if __name__ == "__main__": demo()` block
- Must not hardcode API keys

### New Module or Section

1. Open an issue to discuss scope
2. Follow the existing module structure
3. Include a `README.md` with learning objectives
4. Add it to the top-level `README.md` module table

---

## Review Process

- All PRs require at least **1 review** before merging
- CI must pass (linting + syntax check)
- Reviewers will check: correctness, clarity, style, runs without errors

---

**Thank you for helping make this course better! 🚀**
