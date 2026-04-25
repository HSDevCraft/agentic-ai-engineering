"""
Capstone Project: Document Agent
================================

Specialist agent for processing and analyzing documents.

Capabilities:
- PDF/DOCX text extraction
- Document summarization
- Key information extraction
- Question answering over documents
- Table and data extraction
"""

import os
import json
from typing import List, Dict, Any, Optional, BinaryIO
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path

try:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from langchain_core.messages import HumanMessage
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False
    ChatOpenAI = OpenAIEmbeddings = HumanMessage = None
    RecursiveCharacterTextSplitter = None
    print("Note: LangChain not installed. Run: pip install langchain langchain-openai")
try:
    from pydantic import BaseModel, Field
except ImportError:
    BaseModel = object
    def Field(*a, **kw): return None

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# =============================================================================
# 1. Data Models
# =============================================================================

class DocumentType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MD = "markdown"
    HTML = "html"
    UNKNOWN = "unknown"


@dataclass
class DocumentChunk:
    """A chunk of document content."""
    content: str
    chunk_index: int
    page_number: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedEntity:
    """An entity extracted from document."""
    entity_type: str
    value: str
    confidence: float
    location: Optional[str] = None


@dataclass
class DocumentMetadata:
    """Metadata about a processed document."""
    filename: str
    document_type: DocumentType
    total_pages: int
    total_chunks: int
    word_count: int
    processed_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


class DocumentAnalysis(BaseModel):
    """Structured output from document analysis."""
    summary: str = Field(description="Document summary")
    key_points: List[str] = Field(description="Key points from document")
    entities: List[Dict[str, Any]] = Field(description="Extracted entities")
    topics: List[str] = Field(description="Main topics covered")
    sentiment: str = Field(description="Overall document sentiment")
    metadata: Dict[str, Any] = Field(description="Document metadata")


class QAResponse(BaseModel):
    """Response to a question about a document."""
    answer: str = Field(description="Answer to the question")
    confidence: float = Field(description="Confidence in the answer", ge=0, le=1)
    sources: List[str] = Field(description="Source chunks used")
    relevant_quotes: List[str] = Field(description="Relevant quotes from document")


# =============================================================================
# 2. Document Processors
# =============================================================================

class DocumentProcessor:
    """Handles document loading and text extraction."""
    
    @staticmethod
    def detect_type(filename: str) -> DocumentType:
        """Detect document type from filename."""
        ext = Path(filename).suffix.lower()
        type_map = {
            ".pdf": DocumentType.PDF,
            ".docx": DocumentType.DOCX,
            ".doc": DocumentType.DOCX,
            ".txt": DocumentType.TXT,
            ".md": DocumentType.MD,
            ".html": DocumentType.HTML,
            ".htm": DocumentType.HTML,
        }
        return type_map.get(ext, DocumentType.UNKNOWN)
    
    @staticmethod
    def extract_text_from_pdf(file_path: str) -> tuple[str, int]:
        """
        Extract text from PDF file.
        
        In production, use:
        - PyPDF2 or pypdf
        - pdfplumber for tables
        - pdf2image + OCR for scanned PDFs
        """
        # Mock implementation
        return "Sample PDF content for demonstration purposes...", 5
    
    @staticmethod
    def extract_text_from_docx(file_path: str) -> tuple[str, int]:
        """
        Extract text from DOCX file.
        
        In production, use:
        - python-docx
        """
        # Mock implementation
        return "Sample DOCX content for demonstration purposes...", 3
    
    @staticmethod
    def extract_text(file_path: str) -> tuple[str, DocumentType, int]:
        """Extract text from any supported document type."""
        doc_type = DocumentProcessor.detect_type(file_path)
        
        if doc_type == DocumentType.PDF:
            text, pages = DocumentProcessor.extract_text_from_pdf(file_path)
        elif doc_type == DocumentType.DOCX:
            text, pages = DocumentProcessor.extract_text_from_docx(file_path)
        elif doc_type == DocumentType.TXT:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            pages = 1
        else:
            text = ""
            pages = 0
        
        return text, doc_type, pages


class TextChunker:
    """Handles text chunking for processing."""
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: List[str] = None
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators or ["\n\n", "\n", ". ", " ", ""]
        )
    
    def chunk_text(self, text: str) -> List[DocumentChunk]:
        """Split text into chunks."""
        splits = self.splitter.split_text(text)
        
        chunks = []
        for i, content in enumerate(splits):
            chunks.append(DocumentChunk(
                content=content,
                chunk_index=i,
                metadata={"char_count": len(content)}
            ))
        
        return chunks


# =============================================================================
# 3. Document Agent
# =============================================================================

class DocumentAgent:
    """
    Document processing and analysis specialist agent.
    
    Workflow:
    1. Load and extract text from document
    2. Chunk text for processing
    3. Generate embeddings for semantic search
    4. Analyze content (summarize, extract entities, etc.)
    5. Answer questions about the document
    """
    
    SYSTEM_PROMPT = """You are an expert document analyst with skills in:
- Extracting key information from documents
- Summarizing complex content
- Identifying important entities (people, organizations, dates, etc.)
- Answering questions based on document content

Your analysis should be:
- Accurate and faithful to the source document
- Well-structured and organized
- Clear about what information comes from the document vs. inference

When answering questions:
1. Base answers strictly on document content
2. Quote relevant passages when helpful
3. Indicate if information is not found in the document
4. Note any ambiguity or uncertainty"""

    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.llm = ChatOpenAI(model=model, temperature=0.3)
        self.embeddings = OpenAIEmbeddings()
        self.processor = DocumentProcessor()
        self.chunker = TextChunker()
        
        # Document storage (in production, use vector DB)
        self.current_document: Optional[str] = None
        self.chunks: List[DocumentChunk] = []
        self.metadata: Optional[DocumentMetadata] = None
    
    def load_document(self, file_path: str) -> DocumentMetadata:
        """
        Load and process a document.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Document metadata
        """
        # Extract text
        text, doc_type, pages = self.processor.extract_text(file_path)
        
        # Chunk text
        self.chunks = self.chunker.chunk_text(text)
        self.current_document = text
        
        # Create metadata
        self.metadata = DocumentMetadata(
            filename=Path(file_path).name,
            document_type=doc_type,
            total_pages=pages,
            total_chunks=len(self.chunks),
            word_count=len(text.split())
        )
        
        return self.metadata
    
    def load_text(self, text: str, filename: str = "document.txt") -> DocumentMetadata:
        """Load document from raw text."""
        self.chunks = self.chunker.chunk_text(text)
        self.current_document = text
        
        self.metadata = DocumentMetadata(
            filename=filename,
            document_type=DocumentType.TXT,
            total_pages=1,
            total_chunks=len(self.chunks),
            word_count=len(text.split())
        )
        
        return self.metadata
    
    def analyze(self) -> DocumentAnalysis:
        """
        Perform comprehensive analysis of the loaded document.
        
        Returns:
            Structured document analysis
        """
        if not self.current_document:
            raise ValueError("No document loaded")
        
        # Use first few chunks for analysis (to fit context window)
        sample_text = "\n\n".join([c.content for c in self.chunks[:5]])
        
        prompt = f"""Analyze this document and provide a comprehensive analysis.

Document Content:
{sample_text}

Provide your analysis in JSON format:
{{
    "summary": "2-3 paragraph summary of the document",
    "key_points": ["point 1", "point 2", ...],
    "entities": [
        {{"type": "person/org/date/location", "value": "...", "context": "..."}}
    ],
    "topics": ["main topic 1", "main topic 2"],
    "sentiment": "positive/negative/neutral/mixed"
}}"""
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        
        try:
            data = json.loads(response.content)
            return DocumentAnalysis(
                summary=data.get("summary", ""),
                key_points=data.get("key_points", []),
                entities=data.get("entities", []),
                topics=data.get("topics", []),
                sentiment=data.get("sentiment", "neutral"),
                metadata=self.metadata.__dict__ if self.metadata else {}
            )
        except json.JSONDecodeError:
            # Fallback if JSON parsing fails
            return DocumentAnalysis(
                summary=response.content,
                key_points=[],
                entities=[],
                topics=[],
                sentiment="unknown",
                metadata=self.metadata.__dict__ if self.metadata else {}
            )
    
    def summarize(self, max_length: str = "medium") -> str:
        """
        Generate a summary of the document.
        
        Args:
            max_length: "short" (1 para), "medium" (2-3 para), "long" (detailed)
            
        Returns:
            Document summary
        """
        if not self.current_document:
            raise ValueError("No document loaded")
        
        length_instructions = {
            "short": "Provide a brief 1-paragraph summary.",
            "medium": "Provide a 2-3 paragraph summary covering main points.",
            "long": "Provide a detailed summary with sections for key topics."
        }
        
        sample_text = "\n\n".join([c.content for c in self.chunks[:8]])
        
        prompt = f"""Summarize this document.

{length_instructions.get(max_length, length_instructions["medium"])}

Document:
{sample_text}"""
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        return response.content
    
    def ask(self, question: str) -> QAResponse:
        """
        Answer a question about the document.
        
        Args:
            question: Question to answer
            
        Returns:
            Structured QA response
        """
        if not self.current_document:
            raise ValueError("No document loaded")
        
        # Find relevant chunks (in production, use vector similarity)
        relevant_chunks = self._find_relevant_chunks(question, top_k=5)
        
        context = "\n\n---\n\n".join([
            f"[Chunk {c.chunk_index}]: {c.content}"
            for c in relevant_chunks
        ])
        
        prompt = f"""Answer the question based ONLY on the provided document context.

Document Context:
{context}

Question: {question}

Provide your answer in JSON format:
{{
    "answer": "Your answer based on the document",
    "confidence": 0.0-1.0,
    "sources": ["Chunk X", "Chunk Y"],
    "relevant_quotes": ["quote 1", "quote 2"]
}}

If the answer cannot be found in the document, say so and set confidence to 0."""
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        
        try:
            data = json.loads(response.content)
            return QAResponse(
                answer=data.get("answer", ""),
                confidence=data.get("confidence", 0.5),
                sources=data.get("sources", []),
                relevant_quotes=data.get("relevant_quotes", [])
            )
        except json.JSONDecodeError:
            return QAResponse(
                answer=response.content,
                confidence=0.5,
                sources=[],
                relevant_quotes=[]
            )
    
    def extract_entities(self, entity_types: List[str] = None) -> List[ExtractedEntity]:
        """
        Extract specific entities from the document.
        
        Args:
            entity_types: Types to extract (e.g., ["person", "date", "money"])
            
        Returns:
            List of extracted entities
        """
        if not self.current_document:
            raise ValueError("No document loaded")
        
        types = entity_types or ["person", "organization", "date", "location", "money"]
        sample_text = "\n\n".join([c.content for c in self.chunks[:5]])
        
        prompt = f"""Extract all entities of these types from the document: {', '.join(types)}

Document:
{sample_text}

Respond in JSON format:
{{
    "entities": [
        {{"type": "entity_type", "value": "entity value", "confidence": 0.9, "context": "surrounding text"}}
    ]
}}"""
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        
        try:
            data = json.loads(response.content)
            return [
                ExtractedEntity(
                    entity_type=e.get("type", "unknown"),
                    value=e.get("value", ""),
                    confidence=e.get("confidence", 0.5),
                    location=e.get("context")
                )
                for e in data.get("entities", [])
            ]
        except json.JSONDecodeError:
            return []
    
    def extract_tables(self) -> List[Dict[str, Any]]:
        """
        Extract tables from the document.
        
        Returns:
            List of tables as dictionaries
        """
        # In production, use specialized table extraction
        # For PDFs: pdfplumber, camelot
        # For DOCX: python-docx tables
        return []
    
    def _find_relevant_chunks(
        self, 
        query: str, 
        top_k: int = 5
    ) -> List[DocumentChunk]:
        """Find chunks most relevant to a query."""
        # In production, use vector similarity search
        # For now, simple keyword matching
        query_words = set(query.lower().split())
        
        scored_chunks = []
        for chunk in self.chunks:
            chunk_words = set(chunk.content.lower().split())
            overlap = len(query_words & chunk_words)
            scored_chunks.append((overlap, chunk))
        
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        return [chunk for _, chunk in scored_chunks[:top_k]]
    
    def run(self, request: str) -> Dict[str, Any]:
        """
        Handle a document processing request.
        
        This is the main entry point called by the orchestrator.
        """
        # Parse request to determine action
        request_lower = request.lower()
        
        if "summarize" in request_lower or "summary" in request_lower:
            summary = self.summarize()
            return {"action": "summarize", "result": summary}
        
        elif "analyze" in request_lower:
            analysis = self.analyze()
            return {"action": "analyze", "result": analysis.dict()}
        
        elif "extract" in request_lower:
            entities = self.extract_entities()
            return {"action": "extract", "result": [e.__dict__ for e in entities]}
        
        elif "?" in request:
            # Treat as a question
            response = self.ask(request)
            return {"action": "qa", "result": response.dict()}
        
        else:
            # Default to analysis
            analysis = self.analyze()
            return {"action": "analyze", "result": analysis.dict()}


# =============================================================================
# 4. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("CAPSTONE: DOCUMENT AGENT")
    print("=" * 60)
    
    print("""
📌 Document Agent Capabilities:

1. DOCUMENT LOADING
   - PDF text extraction
   - DOCX processing
   - Plain text and markdown

2. TEXT PROCESSING
   - Smart chunking
   - Embedding generation
   - Semantic search

3. ANALYSIS
   - Comprehensive summarization
   - Entity extraction
   - Topic identification
   - Sentiment analysis

4. QUESTION ANSWERING
   - Context-based answers
   - Quote extraction
   - Confidence scoring

Usage:
    agent = DocumentAgent()
    
    # Load document
    metadata = agent.load_document("report.pdf")
    print(f"Loaded {metadata.word_count} words in {metadata.total_chunks} chunks")
    
    # Analyze
    analysis = agent.analyze()
    print(analysis.summary)
    
    # Ask questions
    response = agent.ask("What are the main findings?")
    print(f"Answer: {response.answer}")
    print(f"Confidence: {response.confidence:.0%}")
    
    # Extract entities
    entities = agent.extract_entities(["person", "organization"])
    for entity in entities:
        print(f"- {entity.entity_type}: {entity.value}")
    """)


if __name__ == "__main__":
    main()
