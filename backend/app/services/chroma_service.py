import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class ChromaDBService:
    """Service for ChromaDB vector store operations."""
    
    def __init__(self, host: str = "chroma", port: int = 8000):
        """Initialize ChromaDB client.
        
        Args:
            host: ChromaDB host
            port: ChromaDB port
        """
        self.client = chromadb.HttpClient(
            host=host,
            port=port,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection_name = "document_embeddings"
        self.collection = None
        logger.info(f"Connected to ChromaDB at {host}:{port}")
    
    def create_collection(self, embedding_dimension: Optional[int] = None):
        """Create or get the embeddings collection.
        
        Args:
            embedding_dimension: Dimension of embeddings (optional)
        """
        try:
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Using collection: {self.collection_name}")
        except Exception as e:
            logger.error(f"Error creating collection: {str(e)}")
            raise
    
    def add_embeddings(self, chunk_ids: List[str], embeddings: List[List[float]], 
                      texts: List[str], metadatas: List[Dict[str, Any]]):
        """Add embeddings to the collection.
        
        Args:
            chunk_ids: List of chunk identifiers
            embeddings: List of embedding vectors
            texts: List of text chunks
            metadatas: List of metadata dictionaries
        """
        if not self.collection:
            self.create_collection()
        
        # Ensure metadata values are simple types
        clean_metadatas = []
        for meta in metadatas:
            clean_meta = {}
            for key, value in meta.items():
                if isinstance(value, (str, int, float, bool)):
                    clean_meta[key] = value
                elif value is None:
                    clean_meta[key] = ""
                else:
                    clean_meta[key] = str(value)
            clean_metadatas.append(clean_meta)
        
        self.collection.add(
            ids=chunk_ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=clean_metadatas
        )
        logger.debug(f"Added {len(chunk_ids)} embeddings to ChromaDB")
    
    def similarity_search(self, query_embedding: List[float], 
                         max_results: int = 5,
                         filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Perform similarity search.
        
        Args:
            query_embedding: Query embedding vector
            max_results: Maximum number of results
            filters: Optional metadata filters
            
        Returns:
            List of similar documents with scores
        """
        if not self.collection:
            self.create_collection()
        
        where_filter = filters if filters else None
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=max_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        formatted_results = []
        if results['ids'] and len(results['ids']) > 0:
            for i in range(len(results['ids'][0])):
                formatted_results.append({
                    "chunk_id": results['ids'][0][i],
                    "text": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i],
                    "distance": results['distances'][0][i],
                    "similarity_score": 1 - results['distances'][0][i]  # Convert distance to similarity
                })
        
        return formatted_results
    
    def get_by_id(self, chunk_ids: List[str]) -> List[Dict[str, Any]]:
        """Get embeddings by IDs.
        
        Args:
            chunk_ids: List of chunk identifiers
            
        Returns:
            List of documents
        """
        if not self.collection:
            self.create_collection()
        
        results = self.collection.get(
            ids=chunk_ids,
            include=["documents", "metadatas", "embeddings"]
        )
        
        formatted_results = []
        for i in range(len(results['ids'])):
            formatted_results.append({
                "chunk_id": results['ids'][i],
                "text": results['documents'][i],
                "metadata": results['metadatas'][i],
                "embedding": results['embeddings'][i]
            })
        
        return formatted_results
    
    def delete_by_document_id(self, document_id: str):
        """Delete all chunks for a document.
        
        Args:
            document_id: Document identifier
        """
        if not self.collection:
            self.create_collection()
        
        self.collection.delete(
            where={"document_id": document_id}
        )
        logger.info(f"Deleted embeddings for document: {document_id}")
    
    def health_check(self) -> bool:
        """Check if ChromaDB is healthy.
        
        Returns:
            True if healthy, False otherwise
        """
        try:
            self.client.heartbeat()
            return True
        except Exception as e:
            logger.error(f"ChromaDB health check failed: {str(e)}")
            return False
