"""
Module: Open Source LLMs - Local RAG Pipeline
===============================================

Fully local RAG (Retrieval-Augmented Generation):
- Zero API costs
- Complete data privacy
- No internet required after setup

Stack:
  - Embeddings:  sentence-transformers (nomic-embed-text, all-MiniLM, etc.)
  - Vector DB:   ChromaDB (persistent, local)
  - LLM:         Ollama (llama3.2, qwen2.5, mistral, etc.)

Install:
    pip install chromadb sentence-transformers ollama langchain-ollama
    pip install langchain langchain-community pypdf docx2txt
    ollama pull llama3.2
    ollama pull nomic-embed-text
"""

import os
import json
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

try:
    import chromadb
    from chromadb.utils import embedding_functions
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False


# =============================================================================
# 1. Local Embedding Models
# =============================================================================

EMBEDDING_MODELS = {
    # Best quality / size tradeoffs (all free, local)
    "nomic-embed-text":          {"dim": 768,  "size_mb": 274,  "via": "ollama"},
    "all-MiniLM-L6-v2":          {"dim": 384,  "size_mb": 90,   "via": "sentence-transformers"},
    "all-mpnet-base-v2":         {"dim": 768,  "size_mb": 420,  "via": "sentence-transformers"},
    "BAAI/bge-small-en-v1.5":    {"dim": 384,  "size_mb": 133,  "via": "sentence-transformers"},
    "BAAI/bge-base-en-v1.5":     {"dim": 768,  "size_mb": 438,  "via": "sentence-transformers"},
    "BAAI/bge-large-en-v1.5":    {"dim": 1024, "size_mb": 1340, "via": "sentence-transformers"},
    "nomic-ai/nomic-embed-text-v1": {"dim": 768, "size_mb": 274, "via": "sentence-transformers"},
}


class LocalEmbedder:
    """
    Local text embeddings using sentence-transformers.
    No API key. No internet after first download.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        if not ST_AVAILABLE:
            raise ImportError("pip install sentence-transformers")
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"Embedding dim: {self.dimension}")

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts."""
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,   # cosine similarity ready
            show_progress_bar=len(texts) > 100,
            batch_size=32,
        )
        return embeddings.tolist()

    def embed_single(self, text: str) -> List[float]:
        """Embed a single text."""
        return self.embed([text])[0]


class OllamaEmbedder:
    """
    Embeddings via Ollama (e.g. nomic-embed-text).
    Requires: ollama pull nomic-embed-text
    """

    def __init__(self, model: str = "nomic-embed-text"):
        if not OLLAMA_AVAILABLE:
            raise ImportError("pip install ollama")
        self.model = model
        self.client = ollama.Client()

    def embed(self, texts: List[str]) -> List[List[float]]:
        results = []
        for text in texts:
            response = self.client.embeddings(model=self.model, prompt=text)
            results.append(response["embedding"])
        return results

    def embed_single(self, text: str) -> List[float]:
        return self.embed([text])[0]


# =============================================================================
# 2. Document Chunker
# =============================================================================

@dataclass
class DocumentChunk:
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def make_id(content: str, doc_id: str, chunk_idx: int) -> str:
        return hashlib.md5(f"{doc_id}:{chunk_idx}:{content[:50]}".encode()).hexdigest()[:16]


class TextChunker:
    """
    Split documents into overlapping chunks for RAG.
    Respects paragraph and sentence boundaries where possible.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str, doc_id: str = "doc", metadata: Dict = None) -> List[DocumentChunk]:
        """Split text into overlapping chunks."""
        metadata = metadata or {}
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        chunks: List[DocumentChunk] = []
        current = ""
        chunk_idx = 0

        for para in paragraphs:
            if len(current) + len(para) <= self.chunk_size:
                current = (current + "\n\n" + para).strip()
            else:
                if current:
                    chunks.append(DocumentChunk(
                        id=DocumentChunk.make_id(current, doc_id, chunk_idx),
                        content=current,
                        metadata={**metadata, "doc_id": doc_id, "chunk_idx": chunk_idx},
                    ))
                    chunk_idx += 1
                    # Overlap: keep last self.overlap chars
                    current = current[-self.overlap:] + "\n\n" + para if self.overlap else para
                else:
                    current = para

        if current:
            chunks.append(DocumentChunk(
                id=DocumentChunk.make_id(current, doc_id, chunk_idx),
                content=current,
                metadata={**metadata, "doc_id": doc_id, "chunk_idx": chunk_idx},
            ))

        return chunks

    def chunk_file(self, file_path: str) -> List[DocumentChunk]:
        """Load and chunk a file (txt, md, pdf, docx)."""
        path = Path(file_path)
        ext = path.suffix.lower()
        doc_id = path.stem

        if ext in (".txt", ".md"):
            text = path.read_text(encoding="utf-8")
        elif ext == ".pdf":
            text = self._read_pdf(file_path)
        elif ext in (".docx", ".doc"):
            text = self._read_docx(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        return self.chunk_text(text, doc_id=doc_id, metadata={"source": file_path})

    @staticmethod
    def _read_pdf(path: str) -> str:
        try:
            import pypdf
            reader = pypdf.PdfReader(path)
            return "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError:
            raise ImportError("pip install pypdf")

    @staticmethod
    def _read_docx(path: str) -> str:
        try:
            import docx2txt
            return docx2txt.process(path)
        except ImportError:
            raise ImportError("pip install docx2txt")


# =============================================================================
# 3. ChromaDB Vector Store
# =============================================================================

class LocalVectorStore:
    """
    Persistent vector store using ChromaDB.
    Stores documents locally — no cloud, no API keys.
    """

    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        collection_name: str = "documents",
        embedder: Any = None,
    ):
        if not CHROMA_AVAILABLE:
            raise ImportError("pip install chromadb")

        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedder = embedder

        # Persistent ChromaDB client
        self.client = chromadb.PersistentClient(path=persist_dir)

        if embedder is not None:
            # Use custom embedder function
            ef = embedding_functions.EmbeddingFunction()
            ef.__call__ = lambda texts: embedder.embed(texts)
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        else:
            # Use ChromaDB's built-in default embeddings (all-MiniLM-L6-v2)
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                embedding_function=embedding_functions.DefaultEmbeddingFunction(),
                metadata={"hnsw:space": "cosine"},
            )

        print(f"Vector store: {persist_dir}/{collection_name} ({self.collection.count()} docs)")

    def add_chunks(self, chunks: List[DocumentChunk], batch_size: int = 100):
        """Add document chunks to the vector store."""
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            self.collection.add(
                ids=[c.id for c in batch],
                documents=[c.content for c in batch],
                metadatas=[c.metadata for c in batch],
            )
        print(f"Added {len(chunks)} chunks. Total: {self.collection.count()}")

    def search(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[Dict] = None,
    ) -> List[Tuple[str, float, Dict]]:
        """
        Search for relevant chunks.
        Returns list of (content, relevance_score, metadata).
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, self.collection.count()),
            where=where,
            include=["documents", "distances", "metadatas"],
        )

        items = []
        docs = results["documents"][0]
        distances = results["distances"][0]
        metadatas = results["metadatas"][0]

        for doc, dist, meta in zip(docs, distances, metadatas):
            # Convert cosine distance to similarity score
            score = 1.0 - dist
            items.append((doc, score, meta))

        return items

    def delete_collection(self):
        """Clear all documents."""
        self.client.delete_collection(self.collection_name)
        print(f"Deleted collection: {self.collection_name}")

    @property
    def doc_count(self) -> int:
        return self.collection.count()


# =============================================================================
# 4. Local RAG Pipeline
# =============================================================================

@dataclass
class RAGResponse:
    answer: str
    sources: List[Dict[str, Any]]
    query: str
    context_used: str
    model: str
    retrieval_scores: List[float] = field(default_factory=list)


class LocalRAGPipeline:
    """
    Complete local RAG pipeline.

    Flow:
    1. Documents → chunk → embed → store in ChromaDB
    2. Query → embed → retrieve top-k chunks
    3. Context + query → local LLM → answer

    100% local. Zero API costs. Full privacy.
    """

    SYSTEM_PROMPT = """You are a helpful assistant that answers questions based ONLY on the provided context.

Rules:
1. Answer using ONLY the information in the context below
2. If the context doesn't contain the answer, say "I don't have enough information to answer that"
3. Cite the source document when possible
4. Be concise and accurate

Context:
{context}"""

    def __init__(
        self,
        vector_store: LocalVectorStore,
        llm_model: str = "llama3.2",
        top_k: int = 5,
        score_threshold: float = 0.3,
    ):
        if not OLLAMA_AVAILABLE:
            raise ImportError("pip install ollama")

        self.store = vector_store
        self.llm_model = llm_model
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.ollama = ollama.Client()

    def ingest(self, texts: List[str], doc_ids: List[str] = None, metadatas: List[Dict] = None):
        """Add raw texts to the knowledge base."""
        chunker = TextChunker()
        all_chunks: List[DocumentChunk] = []

        for i, text in enumerate(texts):
            doc_id = (doc_ids or [])[i] if doc_ids and i < len(doc_ids) else f"doc_{i}"
            meta = (metadatas or [])[i] if metadatas and i < len(metadatas) else {}
            chunks = chunker.chunk_text(text, doc_id=doc_id, metadata=meta)
            all_chunks.extend(chunks)

        self.store.add_chunks(all_chunks)
        print(f"Ingested {len(texts)} documents as {len(all_chunks)} chunks")

    def ingest_file(self, file_path: str):
        """Load and ingest a file."""
        chunker = TextChunker()
        chunks = chunker.chunk_file(file_path)
        self.store.add_chunks(chunks)
        print(f"Ingested {file_path}: {len(chunks)} chunks")

    def retrieve(self, query: str) -> List[Tuple[str, float, Dict]]:
        """Retrieve relevant chunks for a query."""
        results = self.store.search(query, top_k=self.top_k)
        # Filter by score threshold
        return [(doc, score, meta) for doc, score, meta in results if score >= self.score_threshold]

    def query(self, question: str) -> RAGResponse:
        """Answer a question using RAG."""

        # Step 1: Retrieve
        retrieved = self.retrieve(question)

        if not retrieved:
            return RAGResponse(
                answer="I don't have any relevant information to answer that question.",
                sources=[],
                query=question,
                context_used="",
                model=self.llm_model,
            )

        # Step 2: Build context
        context_parts = []
        sources = []
        scores = []

        for i, (doc, score, meta) in enumerate(retrieved):
            source = meta.get("source", meta.get("doc_id", f"doc_{i}"))
            context_parts.append(f"[Source {i+1}: {source}]\n{doc}")
            sources.append({"source": source, "score": round(score, 3), "preview": doc[:100]})
            scores.append(score)

        context = "\n\n---\n\n".join(context_parts)

        # Step 3: Generate answer
        system = self.SYSTEM_PROMPT.format(context=context)
        response = self.ollama.chat(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
            options={"temperature": 0.3},
        )

        answer = response["message"]["content"]

        return RAGResponse(
            answer=answer,
            sources=sources,
            query=question,
            context_used=context[:500],
            model=self.llm_model,
            retrieval_scores=scores,
        )

    def interactive(self):
        """Start an interactive Q&A session."""
        print(f"\nLocal RAG ready ({self.store.doc_count} chunks). Type 'quit' to exit.\n")
        while True:
            question = input("You: ").strip()
            if question.lower() in ("quit", "exit", "q"):
                break
            if not question:
                continue

            response = self.query(question)
            print(f"\nAnswer: {response.answer}")
            print(f"\nSources used ({len(response.sources)}):")
            for s in response.sources:
                print(f"  • {s['source']} (score={s['score']:.2f})")
            print()


# =============================================================================
# 5. Pre-built Pipeline Factory
# =============================================================================

def create_local_rag(
    persist_dir: str = "./rag_db",
    llm_model: str = "llama3.2",
    embedding_model: str = "BAAI/bge-small-en-v1.5",
    collection_name: str = "knowledge_base",
) -> LocalRAGPipeline:
    """
    Create a ready-to-use local RAG pipeline.
    
    Usage:
        rag = create_local_rag()
        rag.ingest(["Python is a programming language...", "..."])
        answer = rag.query("What is Python?")
        print(answer.answer)
    """
    if ST_AVAILABLE:
        embedder = LocalEmbedder(embedding_model)
    else:
        embedder = None  # Use ChromaDB default

    store = LocalVectorStore(
        persist_dir=persist_dir,
        collection_name=collection_name,
        embedder=embedder,
    )
    return LocalRAGPipeline(store=store, llm_model=llm_model)


# =============================================================================
# 6. Demo
# =============================================================================

SAMPLE_DOCS = [
    """
    Python is a high-level, interpreted programming language created by Guido van Rossum
    and first released in 1991. Python's design philosophy emphasizes code readability
    with the use of significant indentation. It supports multiple programming paradigms,
    including structured, object-oriented, and functional programming.
    Python is widely used in web development, data science, artificial intelligence,
    and scientific computing.
    """,
    """
    LangChain is a framework for developing applications powered by large language models (LLMs).
    It provides tools for chaining together components like prompts, models, memory, and tools.
    Key features include: chains (sequences of calls), agents (LLMs that use tools to solve tasks),
    memory (persist state between calls), and retrieval (load external data).
    LangChain supports OpenAI, Anthropic, HuggingFace, Ollama, and many other LLM providers.
    """,
    """
    RAG (Retrieval-Augmented Generation) is a technique that combines information retrieval
    with language model generation. Instead of relying solely on the model's trained knowledge,
    RAG retrieves relevant documents from a knowledge base and uses them as context
    for the LLM to generate accurate, up-to-date answers.
    Benefits: reduced hallucinations, access to private/recent data, lower cost than fine-tuning.
    """,
    """
    ChromaDB is an open-source embedding database designed for AI applications.
    It stores documents and their vector embeddings locally or in the cloud.
    ChromaDB supports: cosine similarity search, metadata filtering, persistent storage,
    and multiple embedding function integrations.
    It can run fully in-process (no server needed) or as a standalone server.
    """,
]


def main():
    print("=" * 60)
    print("LOCAL RAG PIPELINE (Zero Cloud, Zero API Keys)")
    print("=" * 60)

    print("""
STACK:
  Embeddings: sentence-transformers (BAAI/bge-small-en-v1.5)
  Vector DB:  ChromaDB (persistent, local SQLite)
  LLM:        Ollama (llama3.2 / qwen2.5 / mistral)

SETUP:
  pip install chromadb sentence-transformers ollama
  ollama pull llama3.2
    """)

    if not CHROMA_AVAILABLE:
        print("Install ChromaDB: pip install chromadb")
        return

    if not OLLAMA_AVAILABLE:
        print("Install Ollama: pip install ollama")
        return

    # Check Ollama models
    try:
        client = ollama.Client()
        models = [m["name"] for m in client.list().get("models", [])]
    except Exception:
        models = []

    if not models:
        print("No Ollama models. Run: ollama pull llama3.2")
        return

    llm_model = models[0]
    print(f"Using LLM: {llm_model}")

    # Create pipeline
    print("\n📌 CREATING RAG PIPELINE...")
    if ST_AVAILABLE:
        embedder = LocalEmbedder("BAAI/bge-small-en-v1.5")
    else:
        embedder = None
        print("sentence-transformers not installed — using ChromaDB defaults")

    store = LocalVectorStore(
        persist_dir="./demo_rag_db",
        collection_name="demo",
        embedder=embedder,
    )
    rag = LocalRAGPipeline(store=store, llm_model=llm_model, top_k=3)

    # Ingest sample documents
    print("\n📌 INGESTING DOCUMENTS...")
    rag.ingest(
        texts=SAMPLE_DOCS,
        doc_ids=["python_intro", "langchain_intro", "rag_intro", "chromadb_intro"],
    )

    # Query examples
    print("\n📌 RAG QUERIES:")
    print("-" * 40)

    questions = [
        "What is Python used for?",
        "What is RAG and what are its benefits?",
        "How does LangChain relate to LLMs?",
    ]

    for q in questions:
        print(f"\nQ: {q}")
        response = rag.query(q)
        print(f"A: {response.answer[:300]}")
        print(f"   Sources: {[s['source'] for s in response.sources]}")
        print(f"   Scores:  {response.retrieval_scores}")


if __name__ == "__main__":
    main()
