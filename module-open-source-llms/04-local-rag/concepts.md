# Local RAG Pipelines: 100% Private, Zero Cost

## What is Local RAG?

Local RAG runs the entire retrieval-augmented generation pipeline on your own hardware — no API keys, no data leaving your machine, no per-token costs.

```
CLOUD RAG:
  Your documents → OpenAI Embeddings API → Pinecone (cloud vector DB)
  Your query → OpenAI API → Response
  Issues: API cost, data privacy, internet dependency

LOCAL RAG:
  Your documents → sentence-transformers (local) → ChromaDB (local file)
  Your query → Ollama (local LLM) → Response
  Advantages: Free, private, offline-capable
```

---

## 1. Local RAG Stack

```
COMPONENT          LOCAL OPTION              QUALITY vs CLOUD
─────────────────────────────────────────────────────────────
Embeddings:        sentence-transformers      ~90% of OpenAI
                   nomic-embed-text (Ollama)  ~85% of OpenAI
                   e5-large                   ~95% of OpenAI

Vector DB:         ChromaDB (file-based)      Same as cloud
                   FAISS (in-memory)          Same as cloud
                   Qdrant (optional Docker)   Same as Pinecone

LLM:               Llama 3.1 8B (Ollama)     ~80% of GPT-4o
                   Llama 3.1 70B (Ollama)     ~90% of GPT-4o
                   Qwen 2.5 7B               ~85% of GPT-4o

Document Parser:   pypdf, unstructured        Same as cloud
```

---

## 2. Embedding Models: The Foundation

Embeddings convert text into dense vectors. The quality of embeddings directly determines retrieval quality.

### Choosing an Embedding Model

```
CRITERIA:
  Dimension size:  Higher = better quality, more storage, slower
  Max tokens:      Higher = can embed longer passages without truncation
  Speed:           Smaller models are faster
  Quality:         Measured by MTEB (Massive Text Embedding Benchmark)

RECOMMENDED LOCAL MODELS:
  nomic-embed-text (Ollama):  768 dim, 8192 tokens, MTEB=62.4, fast
  all-MiniLM-L6-v2:           384 dim, 256 tokens,  MTEB=56.3, very fast
  e5-large-v2:                1024 dim, 512 tokens,  MTEB=62.2, medium
  bge-large-en-v1.5:         1024 dim, 512 tokens,  MTEB=64.2, medium
  mxbai-embed-large:         1024 dim, 512 tokens,  MTEB=64.7, best local quality

MATCHING EMBEDDING AND LLM:
  Both must use the same embedding model for indexing and querying!
  If you index with all-MiniLM-L6, query must also use all-MiniLM-L6.
```

### Sentence-Transformers Usage

```python
from sentence_transformers import SentenceTransformer
import numpy as np

# Load model (downloads on first use, cached locally)
model = SentenceTransformer("BAAI/bge-large-en-v1.5")

# Embed documents
documents = [
    "Python is a high-level programming language",
    "Machine learning enables computers to learn from data",
    "Neural networks are inspired by the human brain"
]

embeddings = model.encode(
    documents,
    batch_size=32,          # Process 32 docs at a time
    show_progress_bar=True, # Progress for large datasets
    normalize_embeddings=True  # L2 normalize for cosine similarity
)

print(f"Shape: {embeddings.shape}")  # (3, 1024)

# Embed query (use query prefix for BGE models)
query = "How does machine learning work?"
query_embedding = model.encode(
    f"Represent this sentence for searching relevant passages: {query}",
    normalize_embeddings=True
)

# Compute similarities
similarities = np.dot(embeddings, query_embedding)
print(similarities)  # [0.45, 0.89, 0.67]
```

---

## 3. ChromaDB: Local Vector Database

ChromaDB is the simplest local vector database — stores embeddings in a local file or in-memory.

```python
import chromadb
from sentence_transformers import SentenceTransformer

# Persistent storage (survives restarts)
client = chromadb.PersistentClient(path="./chroma_db")

# Create or get collection
collection = client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"}  # Use cosine similarity
)

# Add documents
embedder = SentenceTransformer("BAAI/bge-large-en-v1.5")

documents = ["Python is a programming language", "Java is also popular"]
embeddings = embedder.encode(documents).tolist()

collection.add(
    ids=["doc_0", "doc_1"],
    embeddings=embeddings,
    documents=documents,
    metadatas=[
        {"source": "intro.txt", "date": "2024-01"},
        {"source": "languages.txt", "date": "2024-01"}
    ]
)

# Query
query = "Tell me about Python"
query_emb = embedder.encode([query]).tolist()

results = collection.query(
    query_embeddings=query_emb,
    n_results=3,
    where={"source": {"$eq": "intro.txt"}}  # Optional metadata filter
)

print(results["documents"])   # Retrieved text chunks
print(results["distances"])   # Similarity scores
print(results["metadatas"])   # Metadata for each result
```

---

## 4. Chunking Strategies

How you split documents dramatically affects retrieval quality.

### Fixed-Size Chunking

```python
def chunk_by_tokens(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64
) -> List[str]:
    """
    Split text into chunks of approximately chunk_size tokens.
    overlap: how many tokens to repeat between chunks (preserves context at boundaries)
    """
    # Estimate tokens (rough: 4 chars ≈ 1 token)
    words = text.split()
    chunks = []
    
    # Convert to token-like units (groups of 4 words ≈ token estimate)
    chunk_words = chunk_size * 4 // 5  # Approximate words per chunk
    overlap_words = overlap * 4 // 5
    
    i = 0
    while i < len(words):
        chunk = words[i:i + chunk_words]
        chunks.append(" ".join(chunk))
        i += chunk_words - overlap_words  # Slide with overlap
    
    return chunks
```

### Sentence-Aware Chunking

```python
import nltk
from typing import List

def chunk_by_sentence(
    text: str,
    max_chunk_size: int = 512,
    min_chunk_size: int = 100
) -> List[str]:
    """
    Split at sentence boundaries. Never split in the middle of a sentence.
    """
    sentences = nltk.sent_tokenize(text)
    
    chunks = []
    current_chunk = []
    current_size = 0
    
    for sentence in sentences:
        sentence_size = len(sentence) // 4  # Rough token estimate
        
        if current_size + sentence_size > max_chunk_size and current_chunk:
            # Flush current chunk
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_size = sentence_size
        else:
            current_chunk.append(sentence)
            current_size += sentence_size
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    # Remove tiny chunks
    return [c for c in chunks if len(c) // 4 >= min_chunk_size]
```

### Which Strategy to Use

| Document Type | Best Strategy | Chunk Size | Overlap |
|---|---|---|---|
| Technical docs | Sentence | 512 tokens | 64 tokens |
| FAQs | Q&A pair | Variable | 0 |
| Code | Function/class | Variable | 0 |
| Long articles | Paragraph | 1024 tokens | 128 tokens |
| Legal/contracts | Clause | 512 tokens | 128 tokens |

---

## 5. Complete Local RAG Pipeline

```python
from sentence_transformers import SentenceTransformer
import chromadb
import ollama

class LocalRAGPipeline:
    def __init__(
        self,
        embedding_model: str = "BAAI/bge-large-en-v1.5",
        llm_model: str = "llama3.1:8b",
        db_path: str = "./rag_db"
    ):
        self.embedder = SentenceTransformer(embedding_model)
        self.llm_model = llm_model
        self.db = chromadb.PersistentClient(path=db_path)
        self.collection = self.db.get_or_create_collection("docs")
    
    def ingest(self, documents: List[str], sources: List[str]):
        """Add documents to the vector store."""
        embeddings = self.embedder.encode(documents, normalize_embeddings=True).tolist()
        
        self.collection.add(
            ids=[f"doc_{i}" for i in range(len(documents))],
            embeddings=embeddings,
            documents=documents,
            metadatas=[{"source": s} for s in sources]
        )
    
    def retrieve(self, query: str, k: int = 5) -> List[str]:
        """Retrieve top-k relevant documents."""
        query_emb = self.embedder.encode([query], normalize_embeddings=True).tolist()
        
        results = self.collection.query(
            query_embeddings=query_emb,
            n_results=k
        )
        return results["documents"][0]
    
    def query(self, question: str) -> str:
        """Full RAG query: retrieve + generate."""
        context_docs = self.retrieve(question)
        context = "\n\n".join([f"[{i+1}] {doc}" for i, doc in enumerate(context_docs)])
        
        prompt = f"""Answer the question using ONLY the provided context.
If the context doesn't contain the answer, say "I don't have enough information."

Context:
{context}

Question: {question}

Answer:"""
        
        response = ollama.chat(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}]
        )
        
        return response["message"]["content"]
```

---

## 6. Interview Questions

**Q: What are the trade-offs of local RAG vs cloud RAG?**
A: Local RAG: zero cost at scale, complete data privacy, works offline, fully customisable. Cloud RAG: better embedding quality (OpenAI's models lead benchmarks), faster and more scalable (no hardware limits), less setup. Choose local when data is sensitive (healthcare, legal, finance), volume is very high (cloud costs too much), or offline is required.

**Q: Why does embedding model selection matter more than the LLM for RAG quality?**
A: In a RAG pipeline, if retrieval fails (wrong documents returned), the best LLM in the world can't produce a correct answer. A weak LLM with perfect retrieval will usually outperform a strong LLM with poor retrieval. Embedding quality directly determines retrieval quality — use MTEB benchmarks to select the best model for your language and domain.

**Q: What chunk size should you use for RAG?**
A: It depends on the query type. Shorter chunks (128-256 tokens) improve retrieval precision — the retrieved chunk is more tightly focused on the relevant content. Longer chunks (512-1024 tokens) provide more context for generation. A common best practice is hierarchical chunking: small chunks for retrieval, return the parent document section for generation.
