from typing import List, Dict, Any
import PyPDF2
import docx
import requests
from bs4 import BeautifulSoup
from io import BytesIO
import logging

logger = logging.getLogger(__name__)


class DocumentExtractor:
    """Service for extracting text from various document formats."""
    
    @staticmethod
    def extract_from_pdf(file_content: bytes) -> str:
        """Extract text from PDF file.
        
        Args:
            file_content: PDF file content as bytes
            
        Returns:
            Extracted text
        """
        try:
            pdf_file = BytesIO(file_content)
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            
            text = []
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text.append(page.extract_text())
            
            return "\n".join(text)
        except Exception as e:
            logger.error(f"Error extracting PDF: {str(e)}")
            raise
    
    @staticmethod
    def extract_from_docx(file_content: bytes) -> str:
        """Extract text from DOCX file.
        
        Args:
            file_content: DOCX file content as bytes
            
        Returns:
            Extracted text
        """
        try:
            doc_file = BytesIO(file_content)
            doc = docx.Document(doc_file)
            
            text = []
            for paragraph in doc.paragraphs:
                text.append(paragraph.text)
            
            return "\n".join(text)
        except Exception as e:
            logger.error(f"Error extracting DOCX: {str(e)}")
            raise
    
    @staticmethod
    def extract_from_txt(file_content: bytes) -> str:
        """Extract text from TXT file.
        
        Args:
            file_content: TXT file content as bytes
            
        Returns:
            Extracted text
        """
        try:
            return file_content.decode('utf-8')
        except UnicodeDecodeError:
            # Try with latin-1 encoding as fallback
            return file_content.decode('latin-1')
    
    @staticmethod
    def extract_from_url(url: str) -> str:
        """Extract text from web page.
        
        Args:
            url: URL of the web page
            
        Returns:
            Extracted text
        """
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Get text
            text = soup.get_text()
            
            # Clean up text
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            return text
        except Exception as e:
            logger.error(f"Error extracting from URL: {str(e)}")
            raise


class TextChunker:
    """Service for splitting text into chunks."""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """Initialize the text chunker.
        
        Args:
            chunk_size: Maximum number of characters per chunk
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks.
        
        Args:
            text: Input text to chunk
            
        Returns:
            List of text chunks
        """
        if not text:
            return []
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            
            # Try to break at sentence boundary
            if end < len(text):
                last_period = chunk.rfind('.')
                last_newline = chunk.rfind('\n')
                break_point = max(last_period, last_newline)
                
                if break_point > self.chunk_overlap:
                    chunk = chunk[:break_point + 1]
                    end = start + break_point + 1
            
            chunks.append(chunk.strip())
            start = end - self.chunk_overlap
        
        return [c for c in chunks if c]  # Remove empty chunks


class DocumentIngestionService:
    """Main service for document ingestion."""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """Initialize the document ingestion service.
        
        Args:
            chunk_size: Maximum number of characters per chunk
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.extractor = DocumentExtractor()
        self.chunker = TextChunker(chunk_size, chunk_overlap)
    
    def process_document(self, file_content: bytes, file_type: str, 
                        metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Process a document and return chunks with metadata.
        
        Args:
            file_content: Document content as bytes
            file_type: Type of document (pdf, docx, txt, url)
            metadata: Document metadata
            
        Returns:
            List of chunks with metadata
        """
        # Extract text based on file type
        if file_type == "pdf":
            text = self.extractor.extract_from_pdf(file_content)
        elif file_type == "docx":
            text = self.extractor.extract_from_docx(file_content)
        elif file_type == "txt":
            text = self.extractor.extract_from_txt(file_content)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
        
        # Split into chunks
        chunks = self.chunker.chunk_text(text)
        
        # Create chunk objects with metadata
        chunk_objects = []
        for idx, chunk in enumerate(chunks):
            chunk_obj = {
                "text": chunk,
                "chunk_index": idx,
                "metadata": {
                    **metadata,
                    "chunk_index": idx,
                    "total_chunks": len(chunks)
                }
            }
            chunk_objects.append(chunk_obj)
        
        return chunk_objects
    
    def process_url(self, url: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Process a URL and return chunks with metadata.
        
        Args:
            url: URL to process
            metadata: Document metadata
            
        Returns:
            List of chunks with metadata
        """
        # Extract text from URL
        text = self.extractor.extract_from_url(url)
        
        # Split into chunks
        chunks = self.chunker.chunk_text(text)
        
        # Create chunk objects with metadata
        chunk_objects = []
        for idx, chunk in enumerate(chunks):
            chunk_obj = {
                "text": chunk,
                "chunk_index": idx,
                "metadata": {
                    **metadata,
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                    "source_url": url
                }
            }
            chunk_objects.append(chunk_obj)
        
        return chunk_objects
