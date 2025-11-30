# RAG System Architecture

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              USER INTERFACE                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    Streamlit Frontend (Port 8501)                    │   │
│  │  • Login/Authentication  • Document Upload  • Chat Interface         │   │
│  │  • Source Citations      • Chat History     • Settings Panel         │   │
│  └────────────────────────────┬────────────────────────────────────────┘   │
└────────────────────────────────┼─────────────────────────────────────────────┘
                                 │ HTTP REST API
                                 │ JWT Bearer Token
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           API LAYER (FastAPI)                                │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │              Backend API Server (Port 8002)                          │   │
│  │  ┌──────────────┐  ┌───────────────┐  ┌──────────────────────┐    │   │
│  │  │   Auth       │  │   Upload      │  │   Chat Endpoint      │    │   │
│  │  │   /token     │  │   /upload     │  │   /chat              │    │   │
│  │  └──────────────┘  └───────┬───────┘  └──────────┬───────────┘    │   │
│  │                            │                      │                 │   │
│  └────────────────────────────┼──────────────────────┼─────────────────┘   │
└────────────────────────────────┼──────────────────────┼──────────────────────┘
                                 │                      │
                    ┌────────────┴────────────┐        │
                    │  Queue Task to Redis    │        │
                    └────────────┬────────────┘        │
                                 ▼                      │
┌─────────────────────────────────────────────────────────────────────────────┐
│                        ASYNC PROCESSING LAYER                                │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │   Redis (Port 6379)         Celery Workers                           │  │
│  │   ┌──────────────┐          ┌────────────────────────────┐          │  │
│  │   │ Task Queue   │─────────▶│  process_document_task()   │          │  │
│  │   │ (Broker)     │          │  process_url_task()        │          │  │
│  │   └──────────────┘          └──────────┬─────────────────┘          │  │
│  │                                        │                              │  │
│  └────────────────────────────────────────┼──────────────────────────────┘  │
└────────────────────────────────────────────┼─────────────────────────────────┘
                                             │
                    ┌────────────────────────┴─────────────────────────┐
                    │                                                  │
                    ▼                                                  ▼
┌──────────────────────────────────────┐    ┌──────────────────────────────────┐
│    DOCUMENT PROCESSING PIPELINE      │    │                                  │
│  ┌──────────────────────────────┐   │    │                                  │
│  │  1. Document Ingestion       │   │    │                                  │
│  │     • PDF (PyPDF2)           │   │    │                                  │
│  │     • DOCX (python-docx)     │   │    │                                  │
│  │     • TXT, URLs (BS4)        │   │    │                                  │
│  └──────────┬───────────────────┘   │    │                                  │
│             ▼                        │    │                                  │
│  ┌──────────────────────────────┐   │    │                                  │
│  │  2. Text Chunking            │   │    │                                  │
│  │     • 500 chars/chunk        │   │    │                                  │
│  │     • 50 chars overlap       │   │    │                                  │
│  └──────────┬───────────────────┘   │    │                                  │
│             ▼                        │    │                                  │
│  ┌──────────────────────────────┐   │    │                                  │
│  │  3. Embedding Generation     │   │    │                                  │
│  │     Sentence Transformers    │   │    │                                  │
│  │     (all-MiniLM-L6-v2)       │   │    │                                  │
│  └──────────┬───────────────────┘   │    │                                  │
└─────────────┼────────────────────────┘    │                                  │
              │                             │                                  │
              │ Dual Storage                │                                  │
    ┌─────────┴──────────┐                 │                                  │
    ▼                    ▼                  │                                  │
┌──────────────────────────────────────────────────────────────────────────────┐
│                          STORAGE LAYER                                       │
│                                                                              │
│  ┌────────────────────────────────┐    ┌──────────────────────────────┐   │
│  │   ElasticSearch (Port 9200)    │    │   ChromaDB (Port 8000)       │   │
│  │                                 │    │                               │   │
│  │  • Full-Text Search (BM25)     │    │  • Vector Embeddings         │   │
│  │  • Metadata Indexing           │    │  • Cosine Similarity         │   │
│  │  • Boolean Filters             │    │  • HNSW Index                │   │
│  │  • Keyword Matching            │    │  • Semantic Search           │   │
│  │                                 │    │                               │   │
│  │  Weight: 40%                   │    │  Weight: 60%                 │   │
│  └────────────┬───────────────────┘    └────────────┬─────────────────┘   │
└───────────────┼─────────────────────────────────────┼──────────────────────┘
                │                                      │
                └──────────────┬───────────────────────┘
                               │ Hybrid Retrieval
                               ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         RAG PIPELINE (Chat Query)                            │
│                                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │  1. Query Embedding Generation                                       │  │
│  │     User Question → Sentence Transformer → Query Vector              │  │
│  └──────────────────────────────────┬───────────────────────────────────┘  │
│                                     ▼                                        │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │  2. Parallel Retrieval                                               │  │
│  │     ┌──────────────────────┐         ┌───────────────────────┐      │  │
│  │     │ ElasticSearch        │         │ ChromaDB              │      │  │
│  │     │ (Keyword Search)     │         │ (Semantic Search)     │      │  │
│  │     │ Returns: Top 5       │         │ Returns: Top 5        │      │  │
│  │     └──────────┬───────────┘         └──────────┬────────────┘      │  │
│  │                └──────────────┬──────────────────┘                   │  │
│  └───────────────────────────────┼──────────────────────────────────────┘  │
│                                  ▼                                           │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │  3. Result Fusion & Ranking                                          │  │
│  │     • Merge results by chunk_id                                      │  │
│  │     • Calculate hybrid_score = 0.4*ES + 0.6*Chroma                   │  │
│  │     • Rank by hybrid score                                           │  │
│  │     • Deduplicate                                                    │  │
│  └──────────────────────────────────┬───────────────────────────────────┘  │
│                                     ▼                                        │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │  4. Context Compaction                                               │  │
│  │     • Format: [Source: filename] text                                │  │
│  │     • Limit to ~2000 tokens (~8000 chars)                            │  │
│  │     • Preserve source attribution                                    │  │
│  └──────────────────────────────────┬───────────────────────────────────┘  │
│                                     ▼                                        │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │  5. LLM Generation                                                   │  │
│  │     ┌────────────────┐              ┌──────────────────────┐        │  │
│  │     │ OpenAI API     │      OR      │ Ollama (Local)       │        │  │
│  │     │ GPT-3.5/GPT-4  │              │ Llama3/Mistral       │        │  │
│  │     └────────┬───────┘              └──────────┬───────────┘        │  │
│  │              └─────────────┬────────────────────┘                    │  │
│  │                            │                                          │  │
│  │     LangChain QA Chain     │                                          │  │
│  │     • Context + Question → Answer                                    │  │
│  │     • Streaming support                                              │  │
│  └──────────────────────────────────┬───────────────────────────────────┘  │
│                                     ▼                                        │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │  6. Response Formation                                               │  │
│  │     • Generated answer text                                          │  │
│  │     • Source citations (document_id, filename, chunk preview)        │  │
│  │     • Similarity scores                                              │  │
│  │     • Processing time                                                │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Component Interaction Flow

### Document Upload Flow
```
User → Streamlit → FastAPI /upload
                      ↓
                 Validate file (size, type)
                      ↓
                 Queue Celery task
                      ↓
                 Return task_id immediately
                      ↓
            Celery Worker picks up task
                      ↓
           ┌──────────┴──────────┐
           ▼                      ▼
    Extract text             Generate chunks
           ↓                      ↓
    Generate embeddings    Create metadata
           ↓                      ↓
           └──────────┬───────────┘
                      ▼
         ┌────────────┴──────────────┐
         ▼                            ▼
   Store in ElasticSearch      Store in ChromaDB
   (metadata + text)           (vectors + metadata)
```

### Chat Query Flow
```
User Question → Streamlit → FastAPI /chat
                               ↓
                        Authenticate (JWT)
                               ↓
                          RAG Engine
                               ↓
              ┌────────────────┴────────────────┐
              ▼                                  ▼
     ElasticSearch Query                ChromaDB Query
     (Keyword Search)                   (Vector Search)
              ▼                                  ▼
     Top 5 results                         Top 5 results
              └────────────────┬────────────────┘
                               ▼
                        Merge & Rank
                        (Hybrid Score)
                               ↓
                      Compact Context
                               ↓
                    LLM Generation (LangChain)
                               ↓
                      Format Response
                      (Answer + Sources)
                               ▼
                     Return to Streamlit
                               ↓
                      Display to User
```

## Technology Stack by Layer

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Frontend** | Streamlit | User interface, chat UI, document upload |
| **API** | FastAPI | REST endpoints, JWT auth, async handling |
| **Auth** | JWT + bcrypt | Secure token-based authentication |
| **Task Queue** | Redis + Celery | Async document processing, scalable workers |
| **Search** | ElasticSearch | Full-text search, metadata indexing, BM25 |
| **Vector DB** | ChromaDB | Dense embeddings, semantic search, HNSW |
| **Embeddings** | Sentence Transformers | Text-to-vector conversion (384-dim) |
| **LLM** | OpenAI / Ollama | Answer generation, context understanding |
| **Orchestration** | LangChain | RAG pipeline, prompt management, chains |
| **Containerization** | Docker Compose | Service orchestration, easy deployment |

## Data Flow Details

### Storage Schema

**ElasticSearch Index (`documents`)**
```json
{
  "chunk_id": "uuid-v4",
  "document_id": "uuid-v4",
  "text": "Chunk content...",
  "filename": "report.pdf",
  "file_type": "pdf",
  "chunk_index": 0,
  "user_id": "admin",
  "metadata": {
    "file_size": 1024000,
    "upload_date": "2025-11-30T12:00:00"
  }
}
```

**ChromaDB Collection (`document_embeddings`)**
```python
{
  "ids": ["chunk-uuid-1", "chunk-uuid-2", ...],
  "embeddings": [[0.1, -0.3, 0.5, ...], ...],  # 384-dim vectors
  "metadatas": [
    {
      "document_id": "doc-uuid",
      "filename": "report.pdf",
      "chunk_index": 0,
      "text": "Chunk content..."
    }
  ]
}
```

## Scalability Considerations

| Component | Scaling Strategy |
|-----------|------------------|
| **Frontend** | Horizontal - Deploy multiple Streamlit instances |
| **Backend API** | Horizontal - Stateless FastAPI, load balancer |
| **Celery Workers** | Horizontal - Add more worker containers |
| **Redis** | Vertical + Redis Cluster for HA |
| **ElasticSearch** | Horizontal - ES cluster with sharding |
| **ChromaDB** | Vertical - Single node (or distributed deployment) |
| **Ollama** | Vertical - GPU instances for faster inference |

## Security Features

```
┌─────────────────────────────────────┐
│         Security Layers             │
├─────────────────────────────────────┤
│ 1. JWT Authentication               │
│    • Token-based access             │
│    • 30-min expiration              │
│    • bcrypt password hashing        │
├─────────────────────────────────────┤
│ 2. Data Isolation                   │
│    • User-scoped queries            │
│    • Filters by user_id             │
├─────────────────────────────────────┤
│ 3. File Validation                  │
│    • 10MB size limit                │
│    • Type whitelist (pdf/docx/txt)  │
├─────────────────────────────────────┤
│ 4. Network Security                 │
│    • Internal Docker network        │
│    • Only frontend/backend exposed  │
├─────────────────────────────────────┤
│ 5. Local LLM Option                 │
│    • Ollama keeps data private      │
│    • No external API calls          │
└─────────────────────────────────────┘
```

## Performance Characteristics

| Operation | Latency | Notes |
|-----------|---------|-------|
| Document Upload | <100ms | Async - immediate return |
| Document Processing | 5-30s | Depends on size, CPU-bound |
| Embedding Generation | 10-50ms/chunk | Sentence Transformers |
| Hybrid Retrieval | 50-200ms | ES + Chroma parallel |
| LLM Generation | 1-3s | OpenAI API latency |
| LLM Generation (Ollama) | 3-10s | Local, CPU/GPU dependent |
| End-to-End Chat | 2-5s | Including all steps |

## Deployment Topology

```
┌────────────────────────────────────────────────────────────┐
│                    Docker Compose Stack                     │
│                                                             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  │
│  │ Streamlit│  │  Backend │  │  Worker  │  │  Ollama  │  │
│  │  :8501   │  │  :8002   │  │          │  │  :11434  │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘  │
│       │             │              │             │         │
│  ┌────┴─────────────┴──────────────┴─────────────┴──────┐ │
│  │              Internal Docker Network                  │ │
│  └────┬─────────────┬──────────────┬─────────────┬──────┘ │
│       │             │              │             │         │
│  ┌────┴─────┐  ┌───┴────┐  ┌──────┴────┐  ┌─────┴─────┐ │
│  │  Redis   │  │   ES   │  │  ChromaDB │  │  Volumes  │ │
│  │  :6379   │  │ :9200  │  │   :8000   │  │  (Data)   │ │
│  └──────────┘  └────────┘  └───────────┘  └───────────┘ │
└────────────────────────────────────────────────────────────┘
        │                                         │
        └─────────── Host Machine ────────────────┘
          Ports: 8501 (UI), 8002 (API)
```

---

*This architecture supports enterprise-scale RAG with hybrid retrieval, async processing, and flexible LLM options (cloud or local).*
