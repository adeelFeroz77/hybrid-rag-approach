from celery import Celery
from app.config import settings
from app.services.elasticsearch_service import ElasticsearchService
from app.services.chroma_service import ChromaDBService
from app.services.embeddings import EmbeddingService
from app.services.ingestion import DocumentIngestionService
import logging
import uuid

logger = logging.getLogger(__name__)

# Create Celery app
celery = Celery(
    'rag_worker',
    broker=f'redis://{settings.REDIS_HOST}:{settings.REDIS_PORT}/{settings.REDIS_DB}',
    backend=f'redis://{settings.REDIS_HOST}:{settings.REDIS_PORT}/{settings.REDIS_DB}'
)

# Celery configuration
celery.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
)

# Initialize services (will be created per task)
def get_services():
    """Get service instances for task execution."""
    es_service = ElasticsearchService(
        host=settings.ELASTICSEARCH_HOST,
        port=settings.ELASTICSEARCH_PORT
    )
    es_service.create_index()
    
    chroma_service = ChromaDBService(
        host=settings.CHROMA_HOST,
        port=settings.CHROMA_PORT
    )
    chroma_service.create_collection()
    
    embedding_service = EmbeddingService(model_name=settings.EMBEDDING_MODEL)
    
    ingestion_service = DocumentIngestionService(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP
    )
    
    return es_service, chroma_service, embedding_service, ingestion_service


@celery.task(name='process_document_task', bind=True)
def process_document_task(self, document_id: str, file_content: bytes, 
                         file_type: str, metadata: dict):
    """Process a document: extract text, chunk, embed, and store.
    
    Args:
        document_id: Unique document identifier
        file_content: Document content as bytes
        file_type: Type of document (pdf, docx, txt)
        metadata: Document metadata
    """
    try:
        logger.info(f"Processing document {document_id} (type: {file_type})")
        
        # Get services
        es_service, chroma_service, embedding_service, ingestion_service = get_services()
        
        # Process document to get chunks
        chunks = ingestion_service.process_document(
            file_content=file_content,
            file_type=file_type,
            metadata=metadata
        )
        
        logger.info(f"Document {document_id} split into {len(chunks)} chunks")
        
        # Process each chunk
        chunk_ids = []
        texts = []
        embeddings = []
        chunk_metadatas = []
        
        for chunk in chunks:
            chunk_id = f"{document_id}_{chunk['chunk_index']}"
            chunk_ids.append(chunk_id)
            texts.append(chunk['text'])
            
            # Prepare metadata for storage
            chunk_metadata = {
                'document_id': document_id,
                'chunk_index': chunk['chunk_index'],
                **chunk['metadata']
            }
            chunk_metadatas.append(chunk_metadata)
        
        # Generate embeddings in batch
        logger.info(f"Generating embeddings for {len(texts)} chunks")
        embeddings = embedding_service.generate_embeddings(texts)
        
        # Store in ElasticSearch
        logger.info(f"Storing chunks in ElasticSearch")
        for i, chunk_id in enumerate(chunk_ids):
            es_service.index_document_chunk(
                chunk_id=chunk_id,
                document_id=document_id,
                text=texts[i],
                chunk_index=i,
                metadata=chunk_metadatas[i]
            )
        
        # Store embeddings in ChromaDB
        logger.info(f"Storing embeddings in ChromaDB")
        chroma_service.add_embeddings(
            chunk_ids=chunk_ids,
            embeddings=embeddings,
            texts=texts,
            metadatas=chunk_metadatas
        )
        
        logger.info(f"Successfully processed document {document_id}")
        
        return {
            'status': 'success',
            'document_id': document_id,
            'num_chunks': len(chunks)
        }
        
    except Exception as e:
        logger.error(f"Error processing document {document_id}: {str(e)}")
        # Update task state
        self.update_state(
            state='FAILURE',
            meta={'exc_type': type(e).__name__, 'exc_message': str(e)}
        )
        raise


@celery.task(name='process_url_task', bind=True)
def process_url_task(self, document_id: str, url: str, metadata: dict):
    """Process a URL: extract text, chunk, embed, and store.
    
    Args:
        document_id: Unique document identifier
        url: URL to process
        metadata: Document metadata
    """
    try:
        logger.info(f"Processing URL {url}")
        
        # Get services
        es_service, chroma_service, embedding_service, ingestion_service = get_services()
        
        # Process URL to get chunks
        chunks = ingestion_service.process_url(url=url, metadata=metadata)
        
        logger.info(f"URL {url} split into {len(chunks)} chunks")
        
        # Process each chunk (similar to document processing)
        chunk_ids = []
        texts = []
        embeddings = []
        chunk_metadatas = []
        
        for chunk in chunks:
            chunk_id = f"{document_id}_{chunk['chunk_index']}"
            chunk_ids.append(chunk_id)
            texts.append(chunk['text'])
            
            chunk_metadata = {
                'document_id': document_id,
                'chunk_index': chunk['chunk_index'],
                **chunk['metadata']
            }
            chunk_metadatas.append(chunk_metadata)
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} chunks")
        embeddings = embedding_service.generate_embeddings(texts)
        
        # Store in ElasticSearch
        logger.info(f"Storing chunks in ElasticSearch")
        for i, chunk_id in enumerate(chunk_ids):
            es_service.index_document_chunk(
                chunk_id=chunk_id,
                document_id=document_id,
                text=texts[i],
                chunk_index=i,
                metadata=chunk_metadatas[i]
            )
        
        # Store embeddings in ChromaDB
        logger.info(f"Storing embeddings in ChromaDB")
        chroma_service.add_embeddings(
            chunk_ids=chunk_ids,
            embeddings=embeddings,
            texts=texts,
            metadatas=chunk_metadatas
        )
        
        logger.info(f"Successfully processed URL {url}")
        
        return {
            'status': 'success',
            'document_id': document_id,
            'url': url,
            'num_chunks': len(chunks)
        }
        
    except Exception as e:
        logger.error(f"Error processing URL {url}: {str(e)}")
        self.update_state(
            state='FAILURE',
            meta={'exc_type': type(e).__name__, 'exc_message': str(e)}
        )
        raise
