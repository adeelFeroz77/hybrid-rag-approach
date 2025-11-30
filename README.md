# RAG System

A production-ready Retrieval-Augmented Generation (RAG) system with hybrid search, document ingestion, and a chat interface.

## 🎯 Features

### 1. Document Ingestion
- **Multi-format support**: PDF, Word documents (.docx), and text files
- **Web scraping**: Extract content from URLs
- **Intelligent chunking**: Automatic text splitting with overlap for context preservation
- **Embeddings generation**: Using Sentence Transformers (all-MiniLM-L6-v2)
- **Dual storage**: Metadata in ElasticSearch, embeddings in ChromaDB

### 2. ElasticSearch Integration
- **Full-text search**: BM25 scoring for keyword matching
- **Boolean filters**: Query by metadata (file type, user, date, etc.)
- **Metadata queries**: Rich document metadata storage and retrieval

### 3. Vector Database (ChromaDB)
- **Dense embeddings**: High-dimensional vector storage
- **Similarity search**: Cosine similarity for semantic matching
- **Efficient retrieval**: HNSW algorithm for fast nearest neighbor search

### 4. RAG Engine
- **Hybrid retrieval**: Combines ElasticSearch (keyword) + ChromaDB (semantic)
- **Smart ranking**: Weighted scoring (60% semantic, 40% keyword)
- **Context compaction**: Intelligent context window management
- **LLM integration**: OpenAI GPT-3.5/4 for answer generation
- **Source citation**: Automatic source attribution with confidence scores

### 5. FastAPI Backend
- **REST API**: RESTful endpoints for all operations
- **JWT authentication**: Secure token-based auth
- **File uploads**: Multi-part form data support
- **Chat queries**: Real-time question answering
- **Health checks**: Service monitoring endpoints

### 6. Celery + Redis
- **Async processing**: Non-blocking document ingestion
- **Task queue**: Redis-backed task management
- **Scalable workers**: Deploy multiple worker instances
- **Progress tracking**: Task status monitoring

### 7. Streamlit Frontend
- **Chat interface**: Clean, intuitive UI
- **Document upload**: Drag-and-drop file upload
- **Source display**: Expandable source citations
- **Chat history**: Persistent conversation tracking

## 🏗️ Architecture

```
┌─────────────┐
│  Streamlit  │ (Frontend - Port 8501)
│   Frontend  │
└──────┬──────┘
       │
       │ HTTP/REST
       │
┌──────▼──────┐     ┌─────────┐
│   FastAPI   │────▶│  Redis  │ (Celery Broker)
│   Backend   │     └────┬────┘
│ (Port 8002) │          │
└──────┬──────┘          │
       │                 │
       │            ┌────▼─────┐
       │            │  Celery  │
       │            │  Worker  │
       │            └────┬─────┘
       │                 │
   ┌───▼────────┬────────▼──────┐
   │            │               │
┌──▼──────┐ ┌──▼────────┐ ┌───▼──────┐
│Elastic  │ │ ChromaDB  │ │Sentence  │
│ Search  │ │  Vector   │ │Transform.│
│         │ │   Store   │ │          │
└─────────┘ └───────────┘ └──────────┘
```

## 🚀 Getting Started

### Prerequisites

- Docker and Docker Compose
- OpenAI API key (for LLM functionality)

### Quick Start

1. **Clone the repository**
   ```bash
   cd c:\Projects\rag-project
   ```

2. **Create environment file**
   ```bash
   copy .env.example .env
   ```

3. **Edit `.env` file**
   - Add your OpenAI API key:
     ```
     OPENAI_API_KEY=sk-your-actual-api-key-here
     ```
   - Customize other settings as needed

4. **Start all services**
   ```bash
   docker-compose up -d
   ```

5. **Access the application**
   - Frontend: http://localhost:8501
   - Backend API: http://localhost:8002
   - API Docs: http://localhost:8002/docs
   - ElasticSearch: http://localhost:9200
   - ChromaDB: http://localhost:8000

### Default Login Credentials

- **Username**: `admin`
- **Password**: `secret`

## 📖 API Documentation

### Authentication

**POST** `/api/v1/token`
```json
{
  "username": "admin",
  "password": "secret"
}
```

Response:
```json
{
  "access_token": "eyJ0eXAiOiJKV1QiLCJhbGc...",
  "token_type": "bearer"
}
```

### Upload Document

**POST** `/api/v1/upload`

Headers: `Authorization: Bearer <token>`

Form data:
- `file`: Document file (PDF, DOCX, TXT)

Response:
```json
{
  "document_id": "uuid",
  "filename": "document.pdf",
  "status": "processing",
  "message": "Document queued for processing",
  "task_id": "celery-task-id"
}
```

### Chat Query

**POST** `/api/v1/chat`

Headers: `Authorization: Bearer <token>`

Request:
```json
{
  "query": "What is the main topic?",
  "max_results": 5,
  "include_sources": true
}
```

Response:
```json
{
  "answer": "The main topic is...",
  "sources": [
    {
      "document_id": "uuid",
      "filename": "document.pdf",
      "chunk_text": "Relevant excerpt...",
      "similarity_score": 0.89,
      "metadata": {}
    }
  ],
  "query": "What is the main topic?",
  "processing_time": 1.23
}
```

## 🛠️ Development

### Project Structure

```
rag-project/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI application
│   │   ├── config.py            # Configuration
│   │   ├── models.py            # Pydantic models
│   │   ├── routes.py            # API routes
│   │   ├── auth.py              # Authentication
│   │   └── services/
│   │       ├── ingestion.py     # Document processing
│   │       ├── embeddings.py    # Embedding generation
│   │       ├── elasticsearch_service.py
│   │       ├── chroma_service.py
│   │       └── rag_engine.py    # RAG pipeline
│   ├── celery_worker.py         # Celery tasks
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
├── frontend/
│   ├── streamlit_app.py         # Streamlit UI
│   └── requirements.txt
├── docker-compose.yml
└── README.md
```

### Running Tests

```bash
# Run backend tests
cd backend
pytest

# Run with coverage
pytest --cov=app
```

### Adding New Document Types

1. Add extractor method in `backend/app/services/ingestion.py`
2. Update `DocumentType` enum in `backend/app/models.py`
3. Add file type validation in `backend/app/routes.py`

## 🔧 Configuration

### Embedding Model

Change the embedding model in `.env`:
```bash
EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2
```

### LLM Model

Switch to GPT-4:
```bash
LLM_MODEL=gpt-4
```

### Chunk Size

Adjust chunking parameters:
```bash
CHUNK_SIZE=1000
CHUNK_OVERLAP=100
```

## 📊 Monitoring

### Health Check

```bash
curl http://localhost:8002/api/v1/health
```

### Service Logs

```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f backend
docker-compose logs -f worker
docker-compose logs -f streamlit
```

## 🔐 Security

- Change `SECRET_KEY` in production
- Use environment variables for sensitive data
- Enable HTTPS in production
- Implement rate limiting
- Add user registration and proper user management

## 🚢 Deployment

### Production Considerations

1. **Use managed services**:
   - AWS OpenSearch (ElasticSearch)
   - Pinecone or Weaviate (Vector DB)
   - AWS ECS or Kubernetes (Containers)

2. **Scale workers**:
   ```bash
   docker-compose up -d --scale worker=3
   ```

3. **Add reverse proxy** (Nginx):
   ```nginx
   location /api/ {
       proxy_pass http://backend:8002;
   }
   ```

4. **Enable monitoring**:
   - Prometheus + Grafana
   - ELK Stack for logs
   - Sentry for error tracking

## 📝 License

MIT License

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📞 Support

For issues and questions, please open a GitHub issue.
