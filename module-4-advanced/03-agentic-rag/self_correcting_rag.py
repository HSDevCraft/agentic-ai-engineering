"""
Module 4.3: Agentic RAG - Self-Correcting Retrieval
===================================================

Agentic RAG adds intelligence to the retrieval process, allowing
the system to evaluate, correct, and improve its own responses.
"""

import os
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field

try:
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()
    _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if os.getenv("OPENAI_API_KEY") else None
except ImportError:
    _client = None

try:
    import chromadb
    from chromadb.utils import embedding_functions
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False
    chromadb = None
    print("Note: chromadb not installed. Run: pip install chromadb")

client = _client  # backward compat


# =============================================================================
# 1. Data Structures
# =============================================================================

@dataclass
class Document:
    """A document chunk with metadata."""
    content: str
    source: str
    chunk_id: str
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """Result of a retrieval operation."""
    documents: list[Document]
    query: str
    relevance_scores: list[float]


@dataclass
class RAGResponse:
    """Complete RAG response with metadata."""
    answer: str
    sources: list[Document]
    confidence: float
    grounded: bool
    iterations: int
    reasoning_trace: list[str]


# =============================================================================
# 2. Vector Store Setup
# =============================================================================

class VectorStore:
    """Simple vector store wrapper around ChromaDB."""
    
    def __init__(self, collection_name: str = "documents"):
        self.client = chromadb.Client()
        self.embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=os.getenv("OPENAI_API_KEY"),
            model_name="text-embedding-3-small"
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn
        )
    
    def add_documents(self, documents: list[Document]):
        """Add documents to the vector store."""
        self.collection.add(
            documents=[d.content for d in documents],
            ids=[d.chunk_id for d in documents],
            metadatas=[{"source": d.source, **d.metadata} for d in documents]
        )
    
    def search(self, query: str, k: int = 5) -> RetrievalResult:
        """Search for relevant documents."""
        results = self.collection.query(
            query_texts=[query],
            n_results=k
        )
        
        documents = []
        scores = results.get("distances", [[]])[0]
        
        for i, (doc_id, content, metadata) in enumerate(zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0]
        )):
            documents.append(Document(
                content=content,
                source=metadata.get("source", "unknown"),
                chunk_id=doc_id,
                metadata=metadata
            ))
        
        return RetrievalResult(
            documents=documents,
            query=query,
            relevance_scores=[1 - s for s in scores]  # Convert distance to similarity
        )


# =============================================================================
# 3. Evaluation Components
# =============================================================================

class ResponseEvaluator:
    """Evaluates RAG responses for quality and grounding."""
    
    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.model = model
    
    def check_grounding(self, response: str, context: str) -> tuple[bool, str]:
        """
        Check if the response is grounded in the provided context.
        Returns (is_grounded, explanation).
        """
        prompt = f"""Evaluate if the following response is fully grounded in the provided context.
A response is grounded if ALL claims and facts in the response can be directly supported by the context.

Context:
{context}

Response:
{response}

Evaluate strictly. Respond in this format:
GROUNDED: [YES/NO]
EXPLANATION: [Brief explanation of your evaluation]
UNSUPPORTED_CLAIMS: [List any claims not supported by context, or "None"]"""

        result = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        
        output = result.choices[0].message.content
        is_grounded = "GROUNDED: YES" in output.upper()
        
        return is_grounded, output
    
    def check_relevance(self, response: str, query: str) -> tuple[bool, float]:
        """
        Check if the response actually answers the query.
        Returns (answers_query, relevance_score).
        """
        prompt = f"""Evaluate if the following response adequately answers the user's question.

Question: {query}

Response: {response}

Rate on a scale of 0-10 where:
- 0-3: Does not answer the question
- 4-6: Partially answers the question
- 7-10: Fully answers the question

Respond in this format:
SCORE: [0-10]
EXPLANATION: [Why this score]"""

        result = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        
        output = result.choices[0].message.content
        
        # Extract score
        try:
            score_line = [l for l in output.split('\n') if 'SCORE:' in l][0]
            score = int(score_line.split(':')[1].strip().split()[0])
        except:
            score = 5  # Default to middle if parsing fails
        
        return score >= 7, score / 10
    
    def evaluate_documents(self, query: str, documents: list[Document]) -> list[tuple[Document, float]]:
        """Evaluate document relevance to query."""
        prompt = f"""Rate the relevance of each document to the query on a scale of 0-10.

Query: {query}

Documents:
{chr(10).join(f"[{i}] {d.content[:200]}..." for i, d in enumerate(documents))}

Respond with scores for each document index:
0: [score]
1: [score]
..."""

        result = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        
        # Parse scores (simplified)
        scores = []
        for i, doc in enumerate(documents):
            try:
                # Simple parsing
                scores.append((doc, 0.7))  # Placeholder
            except:
                scores.append((doc, 0.5))
        
        return scores


# =============================================================================
# 4. Query Processing
# =============================================================================

class QueryProcessor:
    """Processes and enhances queries for better retrieval."""
    
    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.model = model
    
    def expand_query(self, query: str) -> list[str]:
        """Generate query variations for better retrieval."""
        prompt = f"""Generate 3 alternative phrasings of this search query to improve retrieval.
Keep the same meaning but use different words and structures.

Original query: {query}

Format:
1. [variation 1]
2. [variation 2]
3. [variation 3]"""

        result = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        
        output = result.choices[0].message.content
        variations = [query]  # Include original
        
        for line in output.split('\n'):
            line = line.strip()
            if line and line[0].isdigit():
                # Remove numbering
                variation = line.split('.', 1)[-1].strip()
                if variation:
                    variations.append(variation)
        
        return variations[:4]  # Max 4 variations
    
    def decompose_query(self, query: str) -> list[str]:
        """Decompose complex query into sub-queries."""
        prompt = f"""If this query is complex and would benefit from being broken into sub-questions, 
decompose it. If it's already simple, just return it as is.

Query: {query}

Format (if decomposition needed):
SUB_QUERIES:
1. [sub-query 1]
2. [sub-query 2]

Format (if no decomposition needed):
SIMPLE: [original query]"""

        result = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        
        output = result.choices[0].message.content
        
        if "SIMPLE:" in output:
            return [query]
        
        sub_queries = []
        for line in output.split('\n'):
            line = line.strip()
            if line and line[0].isdigit():
                sq = line.split('.', 1)[-1].strip()
                if sq:
                    sub_queries.append(sq)
        
        return sub_queries if sub_queries else [query]


# =============================================================================
# 5. Agentic RAG System
# =============================================================================

class AgenticRAG:
    """
    Self-correcting RAG system that:
    1. Retrieves relevant documents
    2. Generates a response
    3. Evaluates grounding and relevance
    4. Iterates if needed
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        model: str = "gpt-4-turbo-preview",
        max_iterations: int = 3
    ):
        self.vector_store = vector_store
        self.model = model
        self.max_iterations = max_iterations
        self.evaluator = ResponseEvaluator(model)
        self.query_processor = QueryProcessor(model)
    
    def generate_response(self, query: str, context: str) -> str:
        """Generate a response given query and context."""
        prompt = f"""Answer the following question based ONLY on the provided context.
If the context doesn't contain enough information, say so.
Do not make up information.

Context:
{context}

Question: {query}

Answer:"""

        result = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        
        return result.choices[0].message.content
    
    def retrieve_with_expansion(self, query: str, k: int = 5) -> list[Document]:
        """Retrieve documents using query expansion."""
        queries = self.query_processor.expand_query(query)
        
        all_docs = {}
        for q in queries:
            result = self.vector_store.search(q, k=k)
            for doc in result.documents:
                if doc.chunk_id not in all_docs:
                    all_docs[doc.chunk_id] = doc
        
        return list(all_docs.values())[:k * 2]  # Return more docs
    
    def run(self, query: str) -> RAGResponse:
        """
        Run the agentic RAG pipeline.
        """
        trace = []
        iteration = 0
        
        # Step 1: Process query
        trace.append(f"Processing query: {query}")
        sub_queries = self.query_processor.decompose_query(query)
        trace.append(f"Sub-queries: {sub_queries}")
        
        all_documents = []
        
        # Step 2: Retrieve for each sub-query
        for sq in sub_queries:
            docs = self.retrieve_with_expansion(sq)
            all_documents.extend(docs)
            trace.append(f"Retrieved {len(docs)} documents for: {sq}")
        
        # Deduplicate
        seen = set()
        unique_docs = []
        for doc in all_documents:
            if doc.chunk_id not in seen:
                seen.add(doc.chunk_id)
                unique_docs.append(doc)
        
        while iteration < self.max_iterations:
            iteration += 1
            trace.append(f"\n--- Iteration {iteration} ---")
            
            # Step 3: Build context
            context = "\n\n---\n\n".join([
                f"Source: {doc.source}\n{doc.content}"
                for doc in unique_docs[:10]
            ])
            
            # Step 4: Generate response
            response = self.generate_response(query, context)
            trace.append(f"Generated response (length: {len(response)})")
            
            # Step 5: Evaluate grounding
            is_grounded, grounding_explanation = self.evaluator.check_grounding(
                response, context
            )
            trace.append(f"Grounding check: {'PASS' if is_grounded else 'FAIL'}")
            
            if not is_grounded:
                trace.append("Response not grounded - retrieving more context")
                # Get more documents
                more_docs = self.retrieve_with_expansion(query, k=10)
                for doc in more_docs:
                    if doc.chunk_id not in seen:
                        seen.add(doc.chunk_id)
                        unique_docs.append(doc)
                continue
            
            # Step 6: Evaluate relevance
            answers_query, relevance_score = self.evaluator.check_relevance(
                response, query
            )
            trace.append(f"Relevance check: score={relevance_score:.2f}")
            
            if not answers_query and iteration < self.max_iterations:
                trace.append("Response doesn't fully answer query - reformulating")
                # Could reformulate query here
                continue
            
            # Success - return response
            return RAGResponse(
                answer=response,
                sources=unique_docs[:5],
                confidence=relevance_score,
                grounded=is_grounded,
                iterations=iteration,
                reasoning_trace=trace
            )
        
        # Max iterations reached
        trace.append("Max iterations reached")
        return RAGResponse(
            answer=response,
            sources=unique_docs[:5],
            confidence=0.5,
            grounded=is_grounded,
            iterations=iteration,
            reasoning_trace=trace
        )


# =============================================================================
# 6. Demonstration
# =============================================================================

def main():
    print("=" * 60)
    print("AGENTIC RAG - SELF-CORRECTING RETRIEVAL")
    print("=" * 60)
    
    print("""
📌 Agentic RAG Workflow:

1. QUERY PROCESSING
   - Expand query with variations
   - Decompose complex queries
   
2. RETRIEVAL
   - Multi-query retrieval
   - Document deduplication
   
3. GENERATION
   - Context-grounded response
   
4. EVALUATION
   - Check grounding (no hallucination)
   - Check relevance (answers question)
   
5. CORRECTION (if needed)
   - Retrieve more context
   - Reformulate query
   - Regenerate response

6. REPEAT until quality threshold met
    """)
    
    print("\n" + "-" * 60)
    print("Example Usage:")
    print("-" * 60)
    print("""
    # Setup
    vector_store = VectorStore("my_documents")
    
    # Add documents
    docs = [
        Document(content="...", source="doc1.pdf", chunk_id="1"),
        Document(content="...", source="doc2.pdf", chunk_id="2"),
    ]
    vector_store.add_documents(docs)
    
    # Create agentic RAG
    rag = AgenticRAG(vector_store)
    
    # Query
    response = rag.run("What are the key features of the product?")
    
    print(f"Answer: {response.answer}")
    print(f"Confidence: {response.confidence}")
    print(f"Grounded: {response.grounded}")
    print(f"Iterations: {response.iterations}")
    """)


if __name__ == "__main__":
    main()
