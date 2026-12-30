import streamlit as st
import requests
import uuid
import os

# --- Page Setup ---
st.set_page_config(
    page_title="CodeSense | AI-Powered Codebase Q&A",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Endpoint definition
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# Initialize Session State variables if they don't exist
if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid.uuid4())
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "repo_report" not in st.session_state:
    st.session_state["repo_report"] = None
if "ingested_url" not in st.session_state:
    st.session_state["ingested_url"] = ""

# --- Modern Custom CSS Inject (Rich Dark-Theme Aesthetics) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Main Background & Glassmorphic Container */
    .stApp {
        background: radial-gradient(circle at 50% 50%, #0d1224 0%, #030712 100%);
        color: #f3f4f6;
    }
    
    /* Glowing Headers */
    .header-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        letter-spacing: -0.05rem;
    }
    .header-subtitle {
        font-size: 1.1rem;
        color: #9ca3af;
        margin-bottom: 2rem;
    }
    
    /* Sidebar / Control Panel Styling */
    section[data-testid="stSidebar"] {
        background-color: rgb(3, 7, 18, 0.6) !important;
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    
    /* Premium Glowing Cards */
    .card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.4);
        backdrop-filter: blur(5px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .card:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 102, 241, 0.4);
    }
    
    /* Citation Chips */
    .citation-chip {
        display: inline-flex;
        align-items: center;
        background: rgba(99, 102, 241, 0.15);
        color: #818cf8;
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 20px;
        padding: 0.2rem 0.6rem;
        font-size: 0.8rem;
        font-family: monospace;
        margin-right: 0.5rem;
        margin-top: 0.4rem;
        text-decoration: none;
        transition: all 0.2s ease;
    }
    .citation-chip:hover {
        background: rgba(99, 102, 241, 0.3);
        color: #ffffff;
        border-color: #818cf8;
    }
    
    /* Input Styling */
    div[data-baseweb="input"] {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 8px !important;
    }
    
    /* Scrollbar Style */
    ::-webkit-scrollbar {
        width: 6px;
        height: 6px;
    }
    ::-webkit-scrollbar-track {
        background: rgba(0, 0, 0, 0.2);
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(255, 255, 255, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# --- Title Header ---
st.markdown("<div class='header-title'>🧠 CodeSense</div>", unsafe_allow_html=True)
st.markdown("<div class='header-subtitle'>Interactive AI Agent for codebase intelligence and semantic Q&A.</div>", unsafe_allow_html=True)

# --- Sidebar Controls (Ingestion & Setup) ---
with st.sidebar:
    st.markdown("### 📥 Repository Ingestion")
    repo_url = st.text_input(
        "GitHub Public URL",
        placeholder="https://github.com/username/repository",
        help="Make sure the repository is public and matches this exact format."
    )
    
    ingest_button = st.button("🚀 Ingest & Index Codebase", use_container_width=True)
    
    if ingest_button and repo_url:
        with st.status("🛠️ Ingesting Codebase...", expanded=True) as status:
            st.write("1. Cloning repository to disk...")
            try:
                # Post requests to backend endpoint
                response = requests.post(f"{API_URL}/ingest", json={"repo_url": repo_url})
                if response.status_code == 200:
                    data = response.json()
                    st.session_state["repo_report"] = data.get("report")
                    st.session_state["ingested_url"] = repo_url
                    
                    status.update(label="✅ Ingestion and Indexing complete!", state="complete")
                    st.toast("Repository ingested successfully!", icon="🎉")
                else:
                    error_detail = response.json().get("detail", "Unknown error")
                    status.update(label="❌ Ingestion failed", state="error")
                    st.error(f"Error: {error_detail}")
            except Exception as e:
                status.update(label="❌ Backend Connection Failed", state="error")
                st.error(f"Could not connect to FastAPI server: {str(e)}")

# --- Left Panel: Repo Intelligence Report ---
col1, col2 = st.columns([1, 2], gap="large")

with col1:
    st.markdown("### 📊 Repo Intelligence")
    
    if st.session_state["repo_report"]:
        report = st.session_state["repo_report"]
        
        # Summary Card
        st.markdown(f"""
        <div class="card">
            <strong>📖 Codebase Overview:</strong><br/>
            <p style="font-size: 0.92rem; color: #d1d5db; margin-top: 0.4rem;">{report.get('repo_summary')}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Tech Stack
        st.markdown("<div class='card'><strong>🛠️ Tech Stack:</strong>", unsafe_allow_html=True)
        languages = report.get("languages", {})
        if languages:
            for lang, count in languages.items():
                st.markdown(f"- **{lang.upper()}**: {count} files")
        else:
            st.write("No languages detected.")
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Complex Files Card
        st.markdown("<div class='card'><strong>🔥 Most Complex Files:</strong>", unsafe_allow_html=True)
        complex_files = report.get("top_complex_files", [])
        if complex_files:
            for item in complex_files[:5]:
                st.markdown(f"- `{item['file_path']}` ({item['chunk_count']} chunks)")
        else:
            st.write("No complex files analyzed.")
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Entry Points Card
        st.markdown("<div class='card'><strong>🚪 Entry Points:</strong>", unsafe_allow_html=True)
        entry_points = report.get("entry_points", [])
        if entry_points:
            for item in entry_points:
                st.markdown(f"- `{item}`")
        # Deep Summaries Card
        with st.expander("🔎 Deep File Summaries"):
            if st.button("Generate Summaries for Top 10 Files", use_container_width=True):
                with st.spinner("Analyzing files with LLM..."):
                    try:
                        res = requests.get(f"{API_URL}/summary")
                        if res.status_code == 200:
                            summary_data = res.json()
                            file_summaries = summary_data.get("file_summaries", {})
                            if file_summaries:
                                for file, summary in file_summaries.items():
                                    st.markdown(f"**📄 `{file}`**")
                                    st.caption(summary)
                                    st.markdown("---")
                            else:
                                st.write("No files summarized.")
                        else:
                            st.error("Failed to generate file summaries.")
                    except Exception as e:
                        st.error(f"Error connecting to summary service: {str(e)}")
    else:
        st.info("Ingest a repository using the sidebar to generate the Intelligence Report.")

# --- Right Panel: Chat Interface ---
with col2:
    st.markdown("### 💬 Code Q&A Agent")
    
    if not st.session_state["ingested_url"]:
        st.warning("Please ingest a repository first in the sidebar control panel.")
    else:
        st.markdown(f"Currently querying: `{st.session_state['ingested_url']}`")
        
        # Display Message History
        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
        
        # Chat Input
        if question := st.chat_input("Ask a question about the codebase (e.g. 'How is authentication handled?')"):
            # Display user message
            with st.chat_message("user"):
                st.write(question)
            
            st.session_state["chat_history"].append({"role": "user", "content": question})
            
            # Send query to backend agent
            with st.chat_message("assistant"):
                with st.spinner("Agent is analyzing codebase..."):
                    try:
                        res = requests.post(
                            f"{API_URL}/chat",
                            json={
                                "question": question,
                                "session_id": st.session_state["session_id"]
                            }
                        )
                        if res.status_code == 200:
                            ans_data = res.json()
                            answer = ans_data.get("answer", "")
                            
                            st.write(answer)
                            
                            st.session_state["chat_history"].append({"role": "assistant", "content": answer})
                        else:
                            err_msg = res.json().get("detail", "Unknown API error occurred")
                            st.error(f"Error: {err_msg}")
                    except Exception as e:
                        st.error(f"Failed to communicate with agent endpoint: {str(e)}")
