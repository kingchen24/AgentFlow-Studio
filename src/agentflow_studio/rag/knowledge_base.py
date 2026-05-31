"""RAG (Retrieval-Augmented Generation) Knowledge Base module."""

import os
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field


@dataclass
class Document:
    """A document in the knowledge base."""
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None


class KnowledgeBase:
    """Simple local knowledge base with vector search using ChromaDB.
    
    Supports:
    - Adding documents with metadata
    - Semantic search with embeddings
    - Keyword search as fallback
    - Document management (add, delete, list)
    """
    
    _instance = None
    
    def __init__(self, persist_directory: str = "./kb_data"):
        self.persist_directory = persist_directory
        self.documents: Dict[str, Document] = {}
        self._collection = None
        self._embedding_function = None
        self._chroma_available = False
        
        # Try to initialize ChromaDB
        try:
            import chromadb
            from chromadb.utils import embedding_functions
            
            os.makedirs(persist_directory, exist_ok=True)
            self._client = chromadb.PersistentClient(path=persist_directory)
            self._embedding_function = embedding_functions.DefaultEmbeddingFunction()
            
            try:
                self._collection = self._client.get_collection("knowledge_base")
            except Exception:
                self._collection = self._client.create_collection(
                    name="knowledge_base",
                    embedding_function=self._embedding_function
                )
            
            self._chroma_available = True
        except ImportError:
            self._chroma_available = False
            print("[KnowledgeBase] ChromaDB not available. Using in-memory keyword search.")
        except Exception as e:
            self._chroma_available = False
            print(f"[KnowledgeBase] ChromaDB initialization failed: {e}. Using in-memory keyword search.")
    
    @classmethod
    def get_instance(cls, persist_directory: str = "./kb_data") -> "KnowledgeBase":
        """Get or create singleton instance."""
        if cls._instance is None:
            cls._instance = cls(persist_directory)
        return cls._instance
    
    def add_document(self, doc_id: str, content: str, metadata: Optional[Dict] = None) -> bool:
        """Add a document to the knowledge base."""
        try:
            doc = Document(
                id=doc_id,
                content=content,
                metadata=metadata or {}
            )
            self.documents[doc_id] = doc
            
            if self._chroma_available and self._collection:
                # ChromaDB requires non-empty metadata
                chroma_metadata = (metadata or {}).copy()
                if not chroma_metadata:
                    chroma_metadata = {"source": "manual", "doc_id": doc_id}
                self._collection.add(
                    ids=[doc_id],
                    documents=[content],
                    metadatas=[chroma_metadata]
                )
            
            return True
        except Exception as e:
            print(f"[KnowledgeBase] Error adding document: {e}")
            return False
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> int:
        """Add multiple documents at once.
        
        Args:
            documents: List of dicts with 'id', 'content', and optional 'metadata'
            
        Returns:
            Number of documents successfully added
        """
        count = 0
        for doc in documents:
            if self.add_document(
                doc_id=doc.get("id", f"doc_{len(self.documents)}"),
                content=doc["content"],
                metadata=doc.get("metadata") or {"source": "batch_import"}
            ):
                count += 1
        return count
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search the knowledge base for relevant documents.
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of matching documents with relevance scores
        """
        if self._chroma_available and self._collection:
            return self._semantic_search(query, top_k)
        else:
            return self._keyword_search(query, top_k)
    
    def _semantic_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Vector-based semantic search using ChromaDB."""
        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=min(top_k, len(self.documents))
            )
            
            output = []
            if results and results.get("ids") and results["ids"][0]:
                for i, doc_id in enumerate(results["ids"][0]):
                    doc = self.documents.get(doc_id)
                    if doc:
                        output.append({
                            "id": doc_id,
                            "content": doc.content[:1000],
                            "metadata": doc.metadata,
                            "score": 1.0 - (results.get("distances", [[1.0]])[0][i] if results.get("distances") else 0.0)
                        })
            return output
        except Exception as e:
            print(f"[KnowledgeBase] Semantic search failed: {e}")
            return self._keyword_search(query, top_k)
    
    def _keyword_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Fallback keyword-based search."""
        query_lower = query.lower()
        query_terms = query_lower.split()
        
        scored = []
        for doc_id, doc in self.documents.items():
            content_lower = doc.content.lower()
            # Score based on term frequency
            score = sum(content_lower.count(term) for term in query_terms)
            if score > 0:
                scored.append({
                    "id": doc_id,
                    "content": doc.content[:1000],
                    "metadata": doc.metadata,
                    "score": score
                })
        
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]
    
    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from the knowledge base."""
        if doc_id in self.documents:
            del self.documents[doc_id]
            if self._chroma_available and self._collection:
                try:
                    self._collection.delete(ids=[doc_id])
                except Exception:
                    pass
            return True
        return False
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """List all documents in the knowledge base."""
        return [
            {
                "id": doc_id,
                "content_preview": doc.content[:200] + "..." if len(doc.content) > 200 else doc.content,
                "metadata": doc.metadata,
                "content_length": len(doc.content)
            }
            for doc_id, doc in self.documents.items()
        ]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get knowledge base statistics."""
        return {
            "total_documents": len(self.documents),
            "total_characters": sum(len(d.content) for d in self.documents.values()),
            "chromadb_enabled": self._chroma_available,
            "persist_directory": self.persist_directory
        }
    
    def clear(self) -> None:
        """Clear all documents from the knowledge base."""
        self.documents.clear()
        if self._chroma_available and self._collection:
            try:
                all_ids = self._collection.get().get("ids", [])
                if all_ids:
                    self._collection.delete(ids=all_ids)
            except Exception:
                pass
