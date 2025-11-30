import streamlit as st
import requests
import os
from typing import List, Dict, Any
import json

# Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://backend:8002/api/v1")
API_TOKEN = None

# Page config
st.set_page_config(
    page_title="RAG System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stButton>button {
        width: 100%;
    }
    .source-box {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
    }
    .chat-message {
        padding: 10px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .user-message {
        background-color: #e3f2fd;
    }
    .assistant-message {
        background-color: #f5f5f5;
    }
</style>
""", unsafe_allow_html=True)


def login(username: str, password: str) -> bool:
    """Login to get JWT token.
    
    Args:
        username: Username
        password: Password
        
    Returns:
        True if login successful
    """
    global API_TOKEN
    
    try:
        response = requests.post(
            f"{API_BASE_URL}/token",
            data={"username": username, "password": password}
        )
        
        if response.status_code == 200:
            data = response.json()
            API_TOKEN = data.get("access_token")
            st.session_state.token = API_TOKEN
            st.session_state.username = username
            return True
        else:
            st.error("Invalid username or password")
            return False
    except Exception as e:
        st.error(f"Login failed: {str(e)}")
        return False


def upload_document(file) -> Dict[str, Any]:
    """Upload a document to the API.
    
    Args:
        file: File to upload
        
    Returns:
        Response data
    """
    try:
        headers = {"Authorization": f"Bearer {st.session_state.token}"}
        files = {"file": (file.name, file, file.type)}
        
        response = requests.post(
            f"{API_BASE_URL}/upload",
            headers=headers,
            files=files
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Upload failed: {response.text}")
            return None
    except Exception as e:
        st.error(f"Upload error: {str(e)}")
        return None


def send_query(query: str, max_results: int = 5) -> Dict[str, Any]:
    """Send a query to the RAG system.
    
    Args:
        query: User query
        max_results: Maximum number of results
        
    Returns:
        Response data
    """
    try:
        headers = {
            "Authorization": f"Bearer {st.session_state.token}",
            "Content-Type": "application/json"
        }
        
        data = {
            "query": query,
            "max_results": max_results,
            "include_sources": True
        }
        
        response = requests.post(
            f"{API_BASE_URL}/chat",
            headers=headers,
            json=data
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Query failed: {response.text}")
            return None
    except Exception as e:
        st.error(f"Query error: {str(e)}")
        return None


def main():
    """Main application."""
    
    # Initialize session state
    if 'token' not in st.session_state:
        st.session_state.token = None
    if 'username' not in st.session_state:
        st.session_state.username = None
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # Login page
    if not st.session_state.token:
        st.title("🤖 RAG System Login")
        
        with st.form("login_form"):
            username = st.text_input("Username", value="admin")
            password = st.text_input("Password", type="password", value="secret")
            submit = st.form_submit_button("Login")
            
            if submit:
                if login(username, password):
                    st.success("Login successful!")
                    st.rerun()
        
        st.info("Default credentials: username='admin', password='secret'")
        return
    
    # Main app
    st.title("🤖 RAG System - Document Q&A")
    
    # Sidebar
    with st.sidebar:
        st.header("Settings")
        
        # Logout button
        if st.button("Logout"):
            st.session_state.token = None
            st.session_state.username = None
            st.session_state.chat_history = []
            st.rerun()
        
        st.divider()
        
        # Document upload
        st.header("📄 Upload Document")
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["pdf", "docx", "txt"],
            help="Upload PDF, DOCX, or TXT files"
        )
        
        if uploaded_file is not None:
            if st.button("Upload"):
                with st.spinner("Uploading and processing..."):
                    result = upload_document(uploaded_file)
                    if result:
                        st.success(f"✅ {result.get('message')}")
                        st.info(f"Document ID: {result.get('document_id')}")
        
        st.divider()
        
        # Query settings
        st.header("⚙️ Query Settings")
        max_results = st.slider(
            "Max results",
            min_value=1,
            max_value=10,
            value=5,
            help="Maximum number of source documents to retrieve"
        )
        
        st.divider()
        
        # Clear chat
        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
    
    # Main chat interface
    st.header("💬 Chat")
    
    # Display chat history
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            st.markdown(
                f'<div class="chat-message user-message"><strong>You:</strong> {message["content"]}</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="chat-message assistant-message"><strong>Assistant:</strong> {message["content"]}</div>',
                unsafe_allow_html=True
            )
            
            # Display sources if available
            if "sources" in message and message["sources"]:
                with st.expander("📚 View Sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(f"""
                        <div class="source-box">
                            <strong>Source {i}: {source.get('filename', 'Unknown')}</strong><br>
                            <small>Similarity: {source.get('similarity_score', 0):.3f}</small><br>
                            <p>{source.get('chunk_text', '')}</p>
                        </div>
                        """, unsafe_allow_html=True)
    
    # Query input
    with st.form("query_form", clear_on_submit=True):
        user_query = st.text_input(
            "Ask a question about your documents:",
            placeholder="What is this document about?"
        )
        submit_query = st.form_submit_button("Send")
        
        if submit_query and user_query:
            # Add user message to history
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_query
            })
            
            # Send query
            with st.spinner("Thinking..."):
                response = send_query(user_query, max_results=max_results)
                
                if response:
                    # Add assistant message to history
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response.get("answer", ""),
                        "sources": response.get("sources", [])
                    })
                    
                    st.rerun()
    
    # Display metrics
    if st.session_state.chat_history:
        st.divider()
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Total Messages", len(st.session_state.chat_history))
        
        with col2:
            user_messages = len([m for m in st.session_state.chat_history if m["role"] == "user"])
            st.metric("Your Questions", user_messages)


if __name__ == "__main__":
    main()
