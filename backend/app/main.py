from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging

from app.config import settings
from app.routes import router, init_services
from app.services.elasticsearch_service import ElasticsearchService
from app.services.chroma_service import ChromaDBService
from app.services.embeddings import EmbeddingService
from app.services.rag_engine import RAGEngine

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="RAG System API",
    description="REST API for RAG (Retrieval-Augmented Generation) system",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
es_service = None
chroma_service = None
embedding_service = None
rag_engine = None


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    global es_service, chroma_service, embedding_service, rag_engine
    
    logger.info("Initializing services...")
    
    try:
        # Initialize ElasticSearch
        es_service = ElasticsearchService(
            host=settings.ELASTICSEARCH_HOST,
            port=settings.ELASTICSEARCH_PORT
        )
        es_service.create_index()
        logger.info("ElasticSearch service initialized")
        
        # Initialize ChromaDB
        chroma_service = ChromaDBService(
            host=settings.CHROMA_HOST,
            port=settings.CHROMA_PORT
        )
        chroma_service.create_collection()
        logger.info("ChromaDB service initialized")
        
        # Initialize Embedding service
        embedding_service = EmbeddingService(model_name=settings.EMBEDDING_MODEL)
        logger.info("Embedding service initialized")
        
        # Initialize RAG engine
        try:
            rag_engine = RAGEngine(
                elasticsearch_service=es_service,
                chroma_service=chroma_service,
                embedding_service=embedding_service,
                llm_provider=settings.LLM_PROVIDER,
                openai_api_key=settings.OPENAI_API_KEY,
                openai_model=settings.LLM_MODEL,
                ollama_host=settings.OLLAMA_HOST,
                ollama_model=settings.OLLAMA_MODEL,
                temperature=settings.LLM_TEMPERATURE
            )
            logger.info("RAG engine initialized")
        except Exception as e:
            logger.error(f"Failed to initialize RAG engine: {str(e)}")
            rag_engine = None
        
        # Initialize routes with services
        init_services(es_service, chroma_service, embedding_service, rag_engine)
        
        logger.info("All services initialized successfully")
        
    except Exception as e:
        logger.error(f"Error initializing services: {str(e)}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down...")


# Include routes
app.include_router(router, prefix="/api/v1", tags=["api"])


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "RAG System API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/ping")
async def ping():
    """Simple ping endpoint."""
    return {"status": "ok"}
