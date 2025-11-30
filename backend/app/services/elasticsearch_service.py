from elasticsearch import Elasticsearch
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class ElasticsearchService:
    """Service for ElasticSearch operations."""
    
    def __init__(self, host: str = "elasticsearch", port: int = 9200):
        """Initialize ElasticSearch client.
        
        Args:
            host: ElasticSearch host
            port: ElasticSearch port
        """
        self.client = Elasticsearch([f"http://{host}:{port}"])
        self.index_name = "documents"
        logger.info(f"Connected to ElasticSearch at {host}:{port}")
    
    def create_index(self):
        """Create the documents index with mapping."""
        if not self.client.indices.exists(index=self.index_name):
            mapping = {
                "mappings": {
                    "properties": {
                        "document_id": {"type": "keyword"},
                        "chunk_id": {"type": "keyword"},
                        "text": {"type": "text", "analyzer": "standard"},
                        "chunk_index": {"type": "integer"},
                        "filename": {"type": "keyword"},
                        "file_type": {"type": "keyword"},
                        "upload_date": {"type": "date"},
                        "file_size": {"type": "long"},
                        "user_id": {"type": "keyword"},
                        "source_url": {"type": "keyword"},
                        "metadata": {"type": "object", "enabled": True}
                    }
                }
            }
            self.client.indices.create(index=self.index_name, body=mapping)
            logger.info(f"Created index: {self.index_name}")
    
    def index_document_chunk(self, chunk_id: str, document_id: str, 
                            text: str, chunk_index: int, 
                            metadata: Dict[str, Any]):
        """Index a document chunk.
        
        Args:
            chunk_id: Unique chunk identifier
            document_id: Document identifier
            text: Chunk text
            chunk_index: Index of chunk in document
            metadata: Additional metadata
        """
        doc = {
            "document_id": document_id,
            "chunk_id": chunk_id,
            "text": text,
            "chunk_index": chunk_index,
            "indexed_at": datetime.utcnow().isoformat(),
            **metadata
        }
        
        self.client.index(index=self.index_name, id=chunk_id, document=doc)
        logger.debug(f"Indexed chunk: {chunk_id}")
    
    def search(self, query: str, max_results: int = 5, 
               filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Full-text search with optional filters.
        
        Args:
            query: Search query
            max_results: Maximum number of results
            filters: Optional filters (e.g., {"file_type": "pdf"})
            
        Returns:
            List of matching documents
        """
        # Build query
        must_clauses = [
            {"match": {"text": {"query": query, "boost": 2.0}}}
        ]
        
        # Add filters
        filter_clauses = []
        if filters:
            for key, value in filters.items():
                filter_clauses.append({"term": {key: value}})
        
        search_body = {
            "query": {
                "bool": {
                    "must": must_clauses,
                    "filter": filter_clauses
                }
            },
            "size": max_results,
            "_source": True
        }
        
        response = self.client.search(index=self.index_name, body=search_body)
        
        results = []
        for hit in response['hits']['hits']:
            result = {
                "chunk_id": hit['_id'],
                "score": hit['_score'],
                **hit['_source']
            }
            results.append(result)
        
        return results
    
    def get_document_chunks(self, document_id: str) -> List[Dict[str, Any]]:
        """Get all chunks for a document.
        
        Args:
            document_id: Document identifier
            
        Returns:
            List of document chunks
        """
        search_body = {
            "query": {
                "term": {"document_id": document_id}
            },
            "sort": [{"chunk_index": "asc"}],
            "size": 1000
        }
        
        response = self.client.search(index=self.index_name, body=search_body)
        
        results = []
        for hit in response['hits']['hits']:
            results.append(hit['_source'])
        
        return results
    
    def delete_document(self, document_id: str):
        """Delete all chunks for a document.
        
        Args:
            document_id: Document identifier
        """
        delete_body = {
            "query": {
                "term": {"document_id": document_id}
            }
        }
        
        self.client.delete_by_query(index=self.index_name, body=delete_body)
        logger.info(f"Deleted document: {document_id}")
    
    def health_check(self) -> bool:
        """Check if ElasticSearch is healthy.
        
        Returns:
            True if healthy, False otherwise
        """
        try:
            return self.client.ping()
        except Exception as e:
            logger.error(f"ElasticSearch health check failed: {str(e)}")
            return False
