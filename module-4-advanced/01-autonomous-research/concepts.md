# Autonomous Research Agents

## What is an Autonomous Research Agent?

A research agent goes beyond answering questions from training data. It actively searches, retrieves, reads, synthesises, and verifies information from external sources — behaving like a skilled human researcher.

```
BASIC LLM:                    RESEARCH AGENT:
────────────────────          ────────────────────────────────
User: "Who are the top        User: "Who are the top AI chip
AI chip makers?"              makers today with current market share?"

LLM: "As of my training       Agent:
data [2023], the top...        1. web_search("AI chip market 2024")
(potentially outdated)         2. fetch_page("gartner AI chips report")
                               3. web_search("NVIDIA AMD Intel AI chips share 2024")
                               4. cross_reference_sources()
                               5. Synthesises verified, current answer
```

---

## 1. Research Agent Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    RESEARCH AGENT                            │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐  │
│  │                  PLANNER                              │  │
│  │  "Break the research question into sub-questions"     │  │
│  └──────────────────────────┬───────────────────────────┘  │
│                             │                               │
│         ┌───────────────────┼───────────────────┐           │
│         ▼                   ▼                   ▼           │
│  ┌─────────────┐   ┌─────────────┐   ┌──────────────┐      │
│  │  WEB SEARCH │   │  DOC READER │   │  API FETCH   │      │
│  │             │   │             │   │              │      │
│  │  DuckDuckGo │   │  arxiv.org  │   │  News APIs   │      │
│  │  Bing/Serp  │   │  Wikipedia  │   │  Data APIs   │      │
│  └─────┬───────┘   └─────┬───────┘   └──────┬───────┘      │
│        │                 │                  │               │
│        └─────────────────┴──────────────────┘               │
│                             │                               │
│                             ▼                               │
│  ┌──────────────────────────────────────────────────────┐  │
│  │                  SYNTHESISER                          │  │
│  │  "Combine findings, resolve conflicts, verify facts"  │  │
│  └──────────────────────────┬───────────────────────────┘  │
│                             │                               │
│                             ▼                               │
│  ┌──────────────────────────────────────────────────────┐  │
│  │                  REPORT GENERATOR                     │  │
│  │  "Format findings with citations"                     │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Research Strategies

### 2.1 Breadth-First vs Depth-First

**Breadth-first:** Cast a wide net first, then drill into promising areas.
```
Query: "Electric vehicle battery technology 2024"

Round 1 (broad):
  search("EV battery technology 2024")         → 5 sources
  search("EV battery breakthroughs")           → 5 sources
  search("solid state battery companies")      → 5 sources

Round 2 (drill down):
  fetch("QuantumScape solid state battery")    → full article
  fetch("Toyota solid state timeline")         → full article
```

**Depth-first:** Follow one thread completely before starting another.
```
Query: "What is QuantumScape's competitive advantage?"

search("QuantumScape technology") → read full article
  → find mention of "anode-free design"
  → search("anode-free battery benefits")
  → read technical paper
  → find "energy density comparison"
  → search("QuantumScape vs traditional Li-ion energy density")
```

**When to use which:**
- Breadth-first: Overview questions, competitive landscapes, surveys
- Depth-first: Technical deep dives, specific claims verification

---

### 2.2 Iterative Deepening

Start with a broad search, then iteratively refine based on what you find:

```python
def iterative_research(initial_query: str, depth: int = 3) -> list:
    findings = []
    queries = [initial_query]
    
    for iteration in range(depth):
        new_queries = []
        for query in queries:
            results = web_search(query)
            findings.extend(results)
            
            # Generate follow-up queries based on findings
            follow_ups = generate_follow_up_queries(query, results)
            new_queries.extend(follow_ups[:2])  # Cap to avoid explosion
        
        queries = new_queries  # Search follow-ups in next iteration
    
    return deduplicate(findings)
```

---

## 3. Source Quality Assessment

Not all sources are equal. A research agent must evaluate source credibility.

### Quality Signals

```python
CREDIBILITY_FACTORS = {
    "domain_authority": {
        ".edu": 0.9,
        ".gov": 0.95,
        "arxiv.org": 0.85,
        "wikipedia.org": 0.7,
        "medium.com": 0.4,
        "unknown_blog.com": 0.2
    },
    "recency": lambda published_date: exponential_decay(published_date),
    "citation_count": lambda n: min(n / 100, 1.0),  # Normalised
    "cross_referenced": lambda n_sources: min(n_sources / 3, 1.0)
}

def score_source(source: dict) -> float:
    domain = extract_domain(source["url"])
    domain_score = CREDIBILITY_FACTORS["domain_authority"].get(domain, 0.5)
    recency_score = CREDIBILITY_FACTORS["recency"](source.get("published_date"))
    cross_ref_score = CREDIBILITY_FACTORS["cross_referenced"](source.get("corroborations", 0))
    
    return 0.4 * domain_score + 0.3 * recency_score + 0.3 * cross_ref_score
```

---

## 4. Fact Extraction and Verification

### Structured Fact Extraction

Instead of returning raw text, extract structured facts with metadata:

```python
@dataclass
class Fact:
    claim: str
    source_url: str
    source_title: str
    published_date: Optional[datetime]
    confidence: float       # 0-1, how confident we are this is true
    corroborations: int     # Number of sources that say the same thing
    contradictions: int     # Number of sources that disagree

# Example:
Fact(
    claim="NVIDIA holds ~80% of the AI chip market",
    source_url="https://gartner.com/...",
    confidence=0.9,
    corroborations=4,  # 4 sources agree
    contradictions=0
)
```

### Cross-Reference Verification

```python
def verify_claim(claim: str, sources: List[str]) -> VerificationResult:
    """
    Search multiple sources to verify a specific claim.
    Returns: corroboration count, contradiction count, confidence
    """
    supporting = []
    contradicting = []
    
    for source in sources[:5]:
        result = ask_llm(
            f"Does this source support or contradict the claim: '{claim}'?\n\nSource: {source}",
            response_format={"type": "json_object"}
        )
        
        if result["verdict"] == "supports":
            supporting.append(source)
        elif result["verdict"] == "contradicts":
            contradicting.append(source)
    
    confidence = len(supporting) / (len(supporting) + len(contradicting) + 0.1)
    
    return VerificationResult(
        claim=claim,
        supporting_count=len(supporting),
        contradicting_count=len(contradicting),
        confidence=confidence
    )
```

---

## 5. Citation Management

A research agent must track where information came from:

```python
class CitationManager:
    def __init__(self):
        self.citations: Dict[str, Citation] = {}
        self.counter = 1
    
    def add(self, url: str, title: str, content: str) -> str:
        """Add citation and return reference marker like [1]."""
        if url in self.citations:
            return self.citations[url].marker
        
        marker = f"[{self.counter}]"
        self.citations[url] = Citation(
            marker=marker,
            url=url,
            title=title,
            content=content[:500]
        )
        self.counter += 1
        return marker
    
    def format_bibliography(self) -> str:
        lines = []
        for url, citation in self.citations.items():
            lines.append(f"{citation.marker} {citation.title}. {url}")
        return "\n".join(lines)

# Usage in report generation:
manager = CitationManager()
ref1 = manager.add("https://gartner.com/...", "Gartner AI Chip Report 2024", content)
report = f"NVIDIA holds ~80% market share {ref1}."
report += f"\n\n## References\n{manager.format_bibliography()}"
```

---

## 6. Research Loop with Self-Correction

The agent should recognise when it doesn't have enough information and keep searching:

```python
def research_with_self_correction(question: str, max_rounds: int = 5) -> str:
    findings = []
    
    for round_num in range(max_rounds):
        # Ask LLM: do we have enough information?
        assessment = llm.evaluate(
            f"""Question: {question}
            
            Current findings: {summarise(findings)}
            
            Do we have enough information to answer confidently?
            What is still missing?
            
            Respond as JSON: {{
                "sufficient": bool,
                "confidence": 0-100,
                "missing": ["list of what's still needed"],
                "additional_queries": ["search queries to fill gaps"]
            }}"""
        )
        
        if assessment["sufficient"] and assessment["confidence"] >= 80:
            break
        
        # Search for missing information
        for query in assessment["additional_queries"][:3]:
            results = web_search(query)
            findings.extend(results)
    
    return synthesise_report(question, findings)
```

---

## 7. Output Formats

Research agents should produce structured, reusable output:

```
FORMAT 1: Executive Report
  - TL;DR (2-3 sentences)
  - Key findings (5-7 bullets with citations)
  - Detailed analysis (500-1000 words)
  - Caveats and limitations
  - References

FORMAT 2: Structured JSON (for downstream processing)
  {
    "question": "...",
    "answer": "...",
    "confidence": 0.85,
    "key_facts": [{claim, source, confidence}, ...],
    "sources": [{url, title, relevance}, ...],
    "generated_at": "2024-01-15T..."
  }

FORMAT 3: Bullet Brief (for time-constrained readers)
  • Finding 1 [source]
  • Finding 2 [source]
  • Bottom line: ...
```

---

## 8. Interview Questions

**Q: How does a research agent decide when it has "enough" information?**
A: Using a self-evaluation step after each research round: the agent assesses completeness and confidence with an LLM call, identifies what's still missing, and generates additional queries. It stops when confidence exceeds a threshold (e.g., 80%) or a maximum number of rounds is reached.

**Q: How do you prevent a research agent from hallucinating facts?**
A: Three mechanisms: (1) strict grounding — the synthesis prompt instructs the model to only cite facts from the retrieved sources, never from training data; (2) citation requirement — every claim must have an inline citation; (3) cross-reference verification — important claims are checked against multiple sources, and contradictions are flagged rather than silently resolved.

**Q: What's the difference between a research agent and RAG?**
A: RAG retrieves from a fixed, pre-indexed knowledge base. A research agent actively searches and fetches from the live web, can follow links, can search multiple times, can adjust its query based on results, and verifies facts across sources. RAG is appropriate for private knowledge bases; research agents are appropriate when the answer requires up-to-date, broad, or verifiable information.
