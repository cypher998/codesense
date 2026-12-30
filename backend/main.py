import os
import json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from collections import Counter

# pyrefly: ignore [missing-import]
from git.exc import GitCommandError

# Import our custom modules
from ingestion import ingest_repository
from embeddings import create_and_save_index
from agent import run_agent_query, get_file_content
from chains import summarize_file_content

app = FastAPI(title="CodeSense API", description="AI-Powered Codebase Q&A")

# Enable CORS so frontend can communicate
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Pydantic Models ---
class IngestRequest(BaseModel):
    repo_url: str

class IngestResponse(BaseModel):
    status: str
    file_count: int
    chunk_count: int
    report: dict

class ChatRequest(BaseModel):
    question: str
    session_id: str

class ChatResponse(BaseModel):
    answer: str
    status: str

# --- Helper to generate intelligence report ---
def generate_repo_report(docs, file_count) -> dict:
    """
    Computes complex files, detected languages, entry points, and general summary.
    """
    # 1. Chunk counts per file
    file_chunks = Counter([doc.metadata["file_path"] for doc in docs])
    top_files = [{"file_path": k, "chunk_count": v} for k, v in file_chunks.most_common(10)]
    
    # 2. Languages breakdown
    languages = Counter([doc.metadata["language"] for doc in docs if doc.metadata.get("language")])
    
    # 3. Detect Entry points
    entry_point_names = {"main.py", "app.py", "index.js", "index.ts", "app.js", "server.js", "manage.py", "setup.py"}
    entry_points = [path for path in file_chunks.keys() if Path(path).name.lower() in entry_point_names]
    
    # 4. Generate one-line summary
    summary = "A code repository containing software components."
    readme_path = Path("cloned_repo/README.md")
    if readme_path.exists():
        try:
            with open(readme_path, "r", encoding="utf-8", errors="ignore") as f:
                readme_content = f.read()[:800]
                summary = summarize_file_content(f"README Summary Context:\n{readme_content}")
        except Exception:
            pass
            
    report = {
        "top_complex_files": top_files,
        "languages": dict(languages),
        "entry_points": entry_points,
        "repo_summary": summary
    }
    
    # Save report metadata to disk
    os.makedirs("index", exist_ok=True)
    with open("index/report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    return report

# --- Routes ---

@app.post("/ingest", response_model=IngestResponse)
async def ingest_repo_endpoint(request: IngestRequest):
    """
    Takes a GitHub URL, clones it, chunks it, and builds a FAISS index.
    """
    try:
        # 1. Run the ingestion pipeline
        print(f"Starting ingestion for: {request.repo_url}")
        ingest_result = ingest_repository(request.repo_url)
        
        docs = ingest_result.get("documents", [])
        file_count = ingest_result.get("file_count", 0)
        
        if not docs:
            raise HTTPException(
                status_code=400, 
                detail="No readable code files found in the repository."
            )
            
        # 2. Run the embeddings pipeline
        print("Generating embeddings and saving FAISS index...")
        create_and_save_index(docs)
        
        # 3. Compute the Repo Intelligence Report
        report = generate_repo_report(docs, file_count)
        
        return IngestResponse(
            status="success",
            file_count=file_count,
            chunk_count=len(docs),
            report=report
        )
        
    except GitCommandError as e:
        print(f"Git Clone Error: {e}")
        raise HTTPException(
            status_code=400, 
            detail="Failed to clone repository. Make sure the URL is correct and the repository is public."
        )
    except Exception as e:
        print(f"Unexpected Error: {e}")
        raise HTTPException(
            status_code=500, 
            detail=f"An internal error occurred during processing: {str(e)}"
        )

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Runs the Q&A ReAct agent on the codebase.
    """
    hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not hf_token or hf_token.startswith("hf_Your"):
        raise HTTPException(
            status_code=400,
            detail="HUGGINGFACEHUB_API_TOKEN is not configured. Please add a valid Hugging Face API Token to the .env file."
        )

    res = run_agent_query(request.question, request.session_id)
    return ChatResponse(
        answer=res.get("answer", ""),
        status=res.get("status", "success")
    )

@app.get("/summary")
async def summary_endpoint():
    """
    Triggers summarize_file chain across top 10 most complex files, returning a repo overview.
    """
    report_path = Path("index/report.json")
    if not report_path.exists():
        raise HTTPException(
            status_code=400,
            detail="No repository has been ingested yet. Please ingest a repository first."
        )
        
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
            
        top_files = report.get("top_complex_files", [])
        
        file_summaries = {}
        for item in top_files[:10]:
            filepath = item["file_path"]
            content = get_file_content(filepath)
            if not content.startswith("Error:"):
                summary = summarize_file_content(content)
                file_summaries[filepath] = summary
                
        return {
            "status": "success",
            "repo_summary": report.get("repo_summary", ""),
            "file_summaries": file_summaries
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to compile repo summary: {str(e)}"
        )

@app.get("/")
def read_root():
    return {"message": "CodeSense API is running. Send a POST request to /ingest."}