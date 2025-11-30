from typing import List, Dict, Any, Tuple, Optional
from langchain.llms import OpenAI
from langchain.chat_models import ChatOpenAI
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import logging

logger = logging.getLogger(__name__)


class RAGEngine:
    """RAG Engine for hybrid retrieval and answer generation."""
    
    def __init__(self, elasticsearch_service, chroma_service, embedding_service,
                 llm_provider: str = "ollama",
                 openai_api_key: Optional[str] = None,
                 openai_model: str = "gpt-3.5-turbo",
                 ollama_host: str = "http://ollama:11434",
                 ollama_model: str = "llama3.2:3b",
                 temperature: float = 0.7):
        """Initialize RAG engine.
        
        Args:
            elasticsearch_service: ElasticSearch service instance
            chroma_service: ChromaDB service instance
            embedding_service: Embedding service instance
            llm_provider: LLM provider ("openai" or "ollama")
            openai_api_key: OpenAI API key (required if provider is "openai")
            openai_model: OpenAI model name
            ollama_host: Ollama server URL
            ollama_model: Ollama model name
            temperature: LLM temperature
        """
        self.es_service = elasticsearch_service
        self.chroma_service = chroma_service
        self.embedding_service = embedding_service
        
        # Initialize LLM based on provider
        if llm_provider == "openai":
            if not openai_api_key:
                raise ValueError("OPENAI_API_KEY required when using OpenAI provider")
            self.llm = ChatOpenAI(
                model_name=openai_model,
                temperature=temperature,
                openai_api_key=openai_api_key
            )
            logger.info(f"RAG engine using OpenAI model: {openai_model}")
        elif llm_provider == "ollama":
            self.llm = Ollama(
                base_url=ollama_host,
                model=ollama_model,
                temperature=temperature
            )
            logger.info(f"RAG engine using Ollama model: {ollama_model} at {ollama_host}")
        else:
            raise ValueError(f"Unknown LLM provider: {llm_provider}. Use 'openai' or 'ollama'")
        
        # Create prompts
        self.qa_prompt = PromptTemplate(
            template="""You are a helpful AI assistant. Use the following context to answer the user's question.
If you cannot find the answer in the context, say so. Always cite your sources by mentioning the document names.

Context:
{context}

Question: {question}

Answer: """,
            input_variables=["context", "question"]
        )
        
        self.qa_chain = LLMChain(llm=self.llm, prompt=self.qa_prompt)
        
        logger.info("RAG engine initialized")
    
    def hybrid_retrieval(self, query: str, max_results: int = 5,
                        filters: Dict[str, Any] = None) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Perform hybrid retrieval using both ElasticSearch and ChromaDB.
        
        Args:
            query: User query
            max_results: Maximum number of results
            filters: Optional filters
            
        Returns:
            Tuple of (retrieved documents, source document IDs)
        """
        # 1. ElasticSearch full-text search
        es_results = self.es_service.search(query, max_results=max_results, filters=filters)
        logger.debug(f"ElasticSearch returned {len(es_results)} results")
        
        # 2. ChromaDB semantic search
        query_embedding = self.embedding_service.generate_embedding(query)
        chroma_results = self.chroma_service.similarity_search(
            query_embedding,
            max_results=max_results,
            filters=filters
        )
        logger.debug(f"ChromaDB returned {len(chroma_results)} results")
        
        # 3. Merge and deduplicate results
        merged_results = self._merge_results(es_results, chroma_results, max_results)
        
        # Extract source document IDs
        source_ids = list(set([r.get('document_id', '') for r in merged_results]))
        
        return merged_results, source_ids
    
    def _merge_results(self, es_results: List[Dict[str, Any]], 
                      chroma_results: List[Dict[str, Any]],
                      max_results: int) -> List[Dict[str, Any]]:
        """Merge and rank results from ElasticSearch and ChromaDB.
        
        Args:
            es_results: Results from ElasticSearch
            chroma_results: Results from ChromaDB
            max_results: Maximum number of results to return
            
        Returns:
            Merged and ranked results
        """
        # Create a dictionary to store unique results by chunk_id
        results_dict = {}
        
        # Add ElasticSearch results (normalize scores to 0-1)
        max_es_score = max([r.get('score', 0) for r in es_results]) if es_results else 1
        for result in es_results:
            chunk_id = result.get('chunk_id')
            normalized_score = result.get('score', 0) / max_es_score if max_es_score > 0 else 0
            
            if chunk_id not in results_dict:
                results_dict[chunk_id] = {
                    'chunk_id': chunk_id,
                    'text': result.get('text', ''),
                    'document_id': result.get('document_id', ''),
                    'filename': result.get('filename', ''),
                    'metadata': result.get('metadata', {}),
                    'es_score': normalized_score,
                    'semantic_score': 0
                }
        
        # Add ChromaDB results
        for result in chroma_results:
            chunk_id = result.get('chunk_id')
            semantic_score = result.get('similarity_score', 0)
            
            if chunk_id in results_dict:
                results_dict[chunk_id]['semantic_score'] = semantic_score
            else:
                metadata = result.get('metadata', {})
                results_dict[chunk_id] = {
                    'chunk_id': chunk_id,
                    'text': result.get('text', ''),
                    'document_id': metadata.get('document_id', ''),
                    'filename': metadata.get('filename', ''),
                    'metadata': metadata,
                    'es_score': 0,
                    'semantic_score': semantic_score
                }
        
        # Calculate hybrid score (weighted average)
        for chunk_id in results_dict:
            es_weight = 0.4
            semantic_weight = 0.6
            results_dict[chunk_id]['hybrid_score'] = (
                es_weight * results_dict[chunk_id]['es_score'] +
                semantic_weight * results_dict[chunk_id]['semantic_score']
            )
        
        # Sort by hybrid score and return top results
        sorted_results = sorted(
            results_dict.values(),
            key=lambda x: x['hybrid_score'],
            reverse=True
        )
        
        return sorted_results[:max_results]
    
    def _compact_context(self, documents: List[Dict[str, Any]], max_tokens: int = 2000) -> str:
        """Compact context from retrieved documents.
        
        Args:
            documents: Retrieved documents
            max_tokens: Maximum tokens for context (approximate)
            
        Returns:
            Compacted context string
        """
        context_parts = []
        current_length = 0
        max_chars = max_tokens * 4  # Rough approximation: 1 token ≈ 4 characters
        
        for doc in documents:
            text = doc.get('text', '')
            filename = doc.get('filename', 'Unknown')
            
            # Format: [Source: filename] text
            formatted_text = f"[Source: {filename}]\n{text}\n"
            
            if current_length + len(formatted_text) > max_chars:
                break
            
            context_parts.append(formatted_text)
            current_length += len(formatted_text)
        
        return "\n".join(context_parts)
    
    def generate_answer(self, query: str, max_results: int = 5,
                       filters: Dict[str, Any] = None) -> Dict[str, Any]:
        """Generate answer using RAG pipeline.
        
        Args:
            query: User query
            max_results: Maximum number of results to retrieve
            filters: Optional filters
            
        Returns:
            Dictionary with answer and sources
        """
        # 1. Hybrid retrieval
        retrieved_docs, source_ids = self.hybrid_retrieval(query, max_results, filters)
        
        if not retrieved_docs:
            return {
                "answer": "I couldn't find any relevant information to answer your question.",
                "sources": [],
                "context_used": ""
            }
        
        # 2. Compact context
        context = self._compact_context(retrieved_docs)
        
        # 3. Generate answer
        try:
            answer = self.qa_chain.run(context=context, question=query)
        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}")
            answer = "I encountered an error while generating the answer. Please try again."
        
        # 4. Format sources
        sources = []
        for doc in retrieved_docs:
            sources.append({
                "document_id": doc.get('document_id', ''),
                "filename": doc.get('filename', ''),
                "chunk_text": doc.get('text', '')[:200] + "...",  # Preview
                "similarity_score": doc.get('hybrid_score', 0),
                "metadata": doc.get('metadata', {})
            })
        
        return {
            "answer": answer,
            "sources": sources,
            "context_used": context
        }
