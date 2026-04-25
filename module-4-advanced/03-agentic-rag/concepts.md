# Agentic RAG: Self-Correcting Retrieval

## What is Agentic RAG?

Standard RAG is a fixed pipeline: retrieve → generate. Agentic RAG uses an agent to control the retrieval process — deciding what to search for, when to search again, and whether the retrieved information is good enough.

```
STANDARD RAG:
  query → [embed] → [retrieve top-k] → [generate] → response
  (one shot, no feedback)

AGENTIC RAG:
  query → [plan retrieval strategy]
       → [retrieve]
       → [evaluate quality]  ─── poor quality ──► [refine query, retrieve again]
       → [generate]
       → [verify answer against sources]  ─── uncertain ──► [retrieve more]
       → response
  (adaptive, self-correcting)
```

---

## 1. Failure Modes in Standard RAG

Understanding why standard RAG fails helps motivate the agentic approach.

### 1.1 Query-Document Mismatch

The user's question and the relevant document use different vocabulary.

```
User query: "How do I fix 401 authentication errors in my API?"
Relevant doc: "Troubleshooting Unauthorized Access Issues in REST Services"

Standard RAG: Low cosine similarity → document not retrieved
Agentic RAG: Rewrites query as "unauthorized access REST API troubleshooting"
             → document retrieved
```

### 1.2 Multi-Hop Questions

The answer requires combining information from multiple documents.

```
Question: "Which of our Q3 product launches had the highest ROI?"
Needs:
  Doc A: Q3 product launches list
  Doc B: Revenue figures by product
  Doc C: Launch cost breakdowns

Standard RAG: Returns 5 docs, but may not have all three types
Agentic RAG: Makes separate queries for each needed data type
```

### 1.3 Low-Relevance Retrieval

Retrieved documents don't actually answer the question.

```
Standard RAG: Returns top-3 docs by vector similarity, passes to LLM anyway
→ LLM hallucinates because docs are tangentially relevant

Agentic RAG: Grades each retrieved doc for relevance
→ Rejects low-grade docs, searches for better ones
```

---

## 2. CRAG (Corrective RAG)

CRAG adds a retrieval evaluator that grades documents and triggers corrective actions.

```
┌─────────────────────────────────────────────────────────────┐
│                      CRAG PIPELINE                           │
│                                                              │
│  Query                                                       │
│    │                                                         │
│    ▼                                                         │
│  Retrieve docs                                               │
│    │                                                         │
│    ▼                                                         │
│  ┌─────────────────┐                                        │
│  │ RELEVANCE GRADER│  LLM grades each doc: relevant/not     │
│  └────────┬────────┘                                        │
│           │                                                  │
│    ┌──────┴───────┐                                         │
│    ▼              ▼                                          │
│ CORRECT         AMBIGUOUS/INCORRECT                          │
│ (≥1 good doc)      │                                        │
│    │               ▼                                        │
│    │        Web Search (backup)                             │
│    │               │                                        │
│    └──────┬────────┘                                        │
│           │                                                  │
│           ▼                                                  │
│  ┌─────────────────┐                                        │
│  │ KNOWLEDGE STRIP │  Decompose docs into key facts         │
│  └────────┬────────┘                                        │
│           │                                                  │
│           ▼                                                  │
│     Generate Answer                                          │
└─────────────────────────────────────────────────────────────┘
```

### Relevance Grading

```python
def grade_document_relevance(question: str, document: str) -> dict:
    """Grade whether a retrieved document is relevant to the question."""
    result = llm.json_complete(
        f"""Grade the relevance of this document to the question.
        
        Question: {question}
        Document: {document[:500]}
        
        Provide a JSON response:
        {{
            "relevant": true/false,
            "score": 0.0-1.0,
            "reason": "brief explanation"
        }}"""
    )
    return result

# Usage in pipeline
scored_docs = []
for doc in retrieved_docs:
    grade = grade_document_relevance(question, doc.content)
    if grade["relevant"] and grade["score"] > 0.5:
        scored_docs.append((doc, grade["score"]))

# Sort by relevance score
scored_docs.sort(key=lambda x: x[1], reverse=True)
```

---

## 3. Self-RAG

Self-RAG is a paradigm where the model decides whether to retrieve at all, and then grades its own generation.

### Reflection Tokens

Self-RAG introduces special tokens that the model predicts:

```
[Retrieve]: Should I retrieve?  YES / NO
[IsRel]: Is this document relevant?  RELEVANT / IRRELEVANT
[IsSup]: Does the retrieved doc support my claim?  FULLY / PARTIALLY / NO
[IsUse]: Is my overall response useful?  5 / 4 / 3 / 2 / 1
```

### Self-RAG Flow

```python
def self_rag_generate(question: str) -> str:
    # 1. Decide whether retrieval is needed
    needs_retrieval = predict_retrieval_token(question)
    
    if not needs_retrieval:
        # Direct generation (factual, common knowledge)
        return generate_direct(question)
    
    # 2. Retrieve documents
    docs = retrieve(question)
    
    # 3. For each doc, generate a candidate response
    candidates = []
    for doc in docs:
        # Grade relevance
        is_relevant = predict_isrel_token(question, doc)
        if not is_relevant:
            continue
        
        # Generate with this document
        response = generate_with_doc(question, doc)
        
        # Grade support (does doc support the response?)
        support = predict_issup_token(response, doc)
        
        # Grade usefulness
        usefulness = predict_isuse_token(question, response)
        
        candidates.append({
            "response": response,
            "support": support,
            "usefulness": usefulness
        })
    
    # 4. Select best response
    return select_best_candidate(candidates)
```

---

## 4. RAG-Fusion: Multiple Query Generation

Generate multiple search queries from different angles, then merge results.

```
User question: "What causes poor model performance after fine-tuning?"

Generated queries:
  1. "reasons for degraded performance after LLM fine-tuning"
  2. "catastrophic forgetting in language model fine-tuning"
  3. "fine-tuning overfitting causes solutions"
  4. "how to prevent performance regression fine-tuning"

Results from all 4 queries → deduplicate → reciprocal rank fusion → top-k
```

```python
def rag_fusion_retrieve(question: str, n_queries: int = 4, top_k: int = 5) -> List[Document]:
    # 1. Generate multiple queries
    queries = llm.generate_queries(question, n=n_queries)
    queries.append(question)  # Include original
    
    # 2. Retrieve for each query
    all_results = {}  # doc_id → (doc, [rank positions])
    for query in queries:
        results = vector_store.search(query, top_k=top_k * 2)
        for rank, doc in enumerate(results):
            if doc.id not in all_results:
                all_results[doc.id] = {"doc": doc, "ranks": []}
            all_results[doc.id]["ranks"].append(rank)
    
    # 3. Reciprocal Rank Fusion (RRF)
    def rrf_score(ranks, k=60):
        return sum(1 / (k + r) for r in ranks)
    
    scored = [(data["doc"], rrf_score(data["ranks"])) 
              for data in all_results.values()]
    scored.sort(key=lambda x: x[1], reverse=True)
    
    return [doc for doc, _ in scored[:top_k]]
```

---

## 5. Hallucination Detection

After generation, verify the response against the sources.

```python
def detect_hallucination(response: str, sources: List[str]) -> HallucinationReport:
    """
    Check each factual claim in the response against the provided sources.
    """
    # 1. Extract claims from response
    claims = extract_factual_claims(response)
    
    # 2. For each claim, check if any source supports it
    verified = []
    unverified = []
    
    for claim in claims:
        supported = False
        for source in sources:
            result = llm.check(
                f"Does this source support the claim?\n\nClaim: {claim}\nSource: {source[:1000]}"
            )
            if result["supported"]:
                supported = True
                break
        
        if supported:
            verified.append(claim)
        else:
            unverified.append(claim)
    
    return HallucinationReport(
        total_claims=len(claims),
        verified=verified,
        unverified=unverified,
        hallucination_rate=len(unverified) / max(len(claims), 1)
    )

# Post-generation check
report = detect_hallucination(response, source_docs)
if report.hallucination_rate > 0.2:
    # Too many unverified claims — re-generate with stricter grounding
    response = regenerate_with_strict_grounding(question, source_docs)
```

---

## 6. Query Decomposition

Break complex questions into simpler sub-questions that can each be answered with a focused retrieval.

```python
def decompose_query(complex_question: str) -> List[str]:
    """Break a complex question into simpler sub-questions."""
    result = llm.json_complete(f"""
    Break this complex question into 2-4 simpler sub-questions, 
    each answerable with a focused database search.
    
    Question: {complex_question}
    
    Return JSON: {{"sub_questions": ["q1", "q2", "q3"]}}
    """)
    return result["sub_questions"]

# Example:
question = "Compare the performance of GPT-4 vs Claude 3 on coding tasks and what are the cost implications?"

sub_questions = decompose_query(question)
# → ["What is GPT-4's performance on coding benchmarks?",
#    "What is Claude 3's performance on coding benchmarks?",
#    "What is GPT-4's pricing per token?",
#    "What is Claude 3's pricing per token?"]

# Retrieve separately for each sub-question
all_docs = []
for sq in sub_questions:
    docs = retrieve(sq)
    all_docs.extend(docs)

# Deduplicate and generate final answer
unique_docs = deduplicate(all_docs)
answer = generate_answer(question, unique_docs)
```

---

## 7. Adaptive Retrieval

Retrieve more context when the agent is uncertain:

```python
def adaptive_retrieve(question: str, initial_k: int = 3, max_k: int = 10) -> str:
    k = initial_k
    
    while k <= max_k:
        docs = retrieve(question, top_k=k)
        response = generate(question, docs)
        confidence = assess_confidence(response)
        
        if confidence >= 0.8:
            return response
        
        # Not confident enough — retrieve more
        k = min(k * 2, max_k)
    
    # Return best attempt with explicit uncertainty
    return f"{response}\n\n[Note: Limited sources available. Confidence: {confidence:.0%}]"
```

---

## 8. Interview Questions

**Q: What is the key difference between standard RAG and agentic RAG?**
A: Standard RAG is a fixed pipeline: retrieve once, generate once. Agentic RAG is adaptive: the agent decides what to retrieve, evaluates whether the retrieved content is relevant, reformulates queries if needed, and may retrieve multiple times before generating. It adds judgment to the retrieval process rather than treating it as a black box.

**Q: How do you handle the case where none of the retrieved documents answer the question?**
A: Three strategies: (1) query reformulation — rewrite the query from a different angle and retry; (2) web search fallback — if internal docs don't have the answer, search the web; (3) graceful degradation — tell the user that the knowledge base doesn't contain relevant information rather than hallucinating an answer.

**Q: What is RAG-Fusion and why does it improve over standard RAG?**
A: RAG-Fusion generates multiple search queries from different angles for the same question, retrieves documents for each, and merges results using Reciprocal Rank Fusion. Documents that appear highly ranked across multiple queries score higher. This improves recall (find more relevant documents) and reduces the impact of vocabulary mismatch — if one query misses a document, another formulation may find it.
