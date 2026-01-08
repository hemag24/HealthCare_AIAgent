"""
Healthcare Research Intelligence Platform - Streamlit UI
"""
import streamlit as st
import sys
from pathlib import Path

# Add src to path
src_dir = Path(__file__).parent.parent.absolute()
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from ui.utils import query_api, format_confidence

# Page Config
st.set_page_config(
    page_title="Healthcare Intelligence Platform",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        font-weight: 700;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #64748B;
    }
    .chat-message {
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .user-message {
        background-color: #E0F2FE;
        border-left: 5px solid #0EA5E9;
    }
    .bot-message {
        background-color: #F8FAFC;
        border-left: 5px solid #6366F1;
    }
    .source-box {
        font-size: 0.85rem;
        color: #475569;
        background-color: #F1F5F9;
        padding: 0.5rem;
        border-radius: 4px;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-header">🧠 Healthcare Research Intelligence</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-Powered Clinical Decision Support</div>', unsafe_allow_html=True)
st.divider()

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    st.info("Backend Protocol: FastAPI")
    st.info("Model: GPT-4 + All-MiniLM-L6-v2")
    st.divider()
    
    st.header("📊 Knowledge Graph Stats")
    # In a real app, fetch these from API
    st.text("Nodes: ~20k")
    st.text("Edges: ~7k")
    st.divider()
    
    st.markdown("### Example Queries")
    examples = [
        "What are the side effects of aspirin?",
        "How does metformin treat diabetes?",
        "What drugs are associated with BRCA1?",
    ]
    
    for ex in examples:
        if st.button(ex):
            # Hack to set chat input
            st.session_state.last_query = ex

# Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "details" in msg:
            with st.expander("Sources & Verification"):
                st.markdown(f"**Confidence:** {msg['details']['confidence']}")
                st.markdown("**Verification Notes:**")
                st.info(msg["details"]["verification"])
                st.markdown("**Sources:**")
                for src in msg["details"]["sources"]:
                    st.code(src, language="text")

# Chat Input
query = st.chat_input("Ask a clinical question...")
# Handle Example Button Click
if "last_query" in st.session_state and st.session_state.last_query:
    query = st.session_state.last_query
    st.session_state.last_query = None

if query:
    # Add User Message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
        
    # Get Bot Response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing medical literature & knowledge graph..."):
            response = query_api(query)
            
            if "error" in response:
                st.error(response["error"])
            else:
                answer = response.get("answer", "No answer generated.")
                confidence = format_confidence(response.get("confidence", 0.0))
                
                st.markdown(answer)
                
                # Save to history with details
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "details": {
                        "confidence": confidence,
                        "verification": response.get("verification_notes", "N/A"),
                        "sources": response.get("sources", [])
                    }
                })
                
                # Show immediate details
                with st.expander("Sources & Verification", expanded=True):
                    col1, col2 = st.columns([1, 2])
                    with col1:
                        st.markdown(f"**Confidence**\n{confidence}")
                    with col2:
                        st.markdown("**Verification**")
                        st.info(response.get("verification_notes", "N/A"))
                    
                    st.markdown("**Cited Sources**")
                    if response.get("sources"):
                        for src in response["sources"]:
                            st.markdown(f"<div class='source-box'>📄 {src}</div>", unsafe_allow_html=True)
                    else:
                        st.text("No specific sources cited.")
