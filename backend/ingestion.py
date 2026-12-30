# Ingestion logic for codebases/files
import os
import shutil
import tempfile
from pathlib import Path
# pyrefly: ignore [missing-import]
from git import Repo
# pyrefly: ignore [missing-import]
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
# pyrefly: ignore [missing-import]
from langchain_core.documents import Document
# pyrefly: ignore [missing-import]
from langchain_huggingface import HuggingFaceEmbeddings
# pyrefly: ignore [missing-import]
import faiss
import numpy as np

# 1. Configuration for filtering
IGNORE_DIRS = {".git", "node_modules", "__pycache__", "dist", "build", "venv", "env", ".next"}
IGNORE_EXTS = {".png", ".jpg", ".jpeg", ".svg", ".ico", ".lock", ".pyc", ".pdf", ".zip"}

# 2. Map extensions to LangChain's semantic language splitters
EXTENSION_MAPPING = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".jsx": Language.JS,
    ".ts": Language.TS,
    ".tsx": Language.TS,
    ".html": Language.HTML,
    ".css": Language.HTML, # CSS isn't natively supported, fallback to HTML-like splitting
    ".cpp": Language.CPP,
    ".java": Language.JAVA,
    
}

def calculate_line_numbers(full_text: str, chunk_start_index: int, chunk_text: str):
    """
    Calculates the exact start and end line numbers of a chunk within the original file.
    """
    # Count how many newlines occur before the chunk starts to get the starting line
    start_line = full_text.count('\n', 0, chunk_start_index) + 1
    # Count how many newlines are inside the chunk to get the ending line
    end_line = start_line + chunk_text.count('\n')
    return start_line, end_line

def ingest_repository(repo_url: str):
    """
    Clones a repo, filters junk, smartly chunks code, and returns LangChain Documents.
    """
    repo_dir = "cloned_repo"
    documents = []
    file_count = 0
    
    try:
        # Check if repository already exists and matches the target URL
        is_same_repo = False
        if os.path.exists(repo_dir) and os.path.isdir(os.path.join(repo_dir, ".git")):
            try:
                repo = Repo(repo_dir)
                origin_url = repo.remotes.origin.url.rstrip("/").lower()
                target_url = repo_url.rstrip("/").lower()
                # Check for match (handling potential .git suffix differences)
                if target_url in origin_url or origin_url in target_url or target_url.replace(".git", "") in origin_url:
                    is_same_repo = True
            except Exception:
                pass
                
        if is_same_repo:
            print(f"Using existing repository cached in {repo_dir}...")
            try:
                repo = Repo(repo_dir)
                origin = repo.remotes.origin
                print("Pulling latest changes...")
                origin.pull()
            except Exception as pe:
                print(f"Notice: Failed to pull latest changes (using cached files directly) - {pe}")
        else:
            print(f"Cloning repository: {repo_url}...")
            shutil.rmtree(repo_dir, ignore_errors=True)
            os.makedirs(repo_dir, exist_ok=True)
            Repo.clone_from(repo_url, repo_dir)
        
        # Walk through the directory tree
        for root, dirs, files in os.walk(repo_dir):
            # Modifying 'dirs' in-place tells os.walk to skip our ignored directories entirely.
            dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
            
            for file in files:
                file_path = Path(root) / file
                ext = file_path.suffix.lower()
                
                if ext in IGNORE_EXTS:
                    continue
                
                # Get the relative path (e.g., "src/components/App.jsx")
                relative_path = str(file_path.relative_to(repo_dir))
                
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        content = f.read()
                        
                    if not content.strip():
                        continue
                        
                    file_count += 1
                    
                    # 3. Choose the right text splitter
                    if ext == ".py":
                        splitter = RecursiveCharacterTextSplitter(
                            separators=["\nclass ", "\ndef ", "\n\n", "\n", " ", ""],
                            chunk_size=500,
                            chunk_overlap=50,
                            add_start_index=True
                        )
                    elif ext in {".js", ".ts", ".jsx", ".tsx"}:
                        splitter = RecursiveCharacterTextSplitter(
                            separators=["\nclass ", "\nfunction ", "\nconst ", "\nlet ", "\nvar ", "\n\n", "\n", " ", ""],
                            chunk_size=500,
                            chunk_overlap=50,
                            add_start_index=True
                        )
                    else:
                        splitter = RecursiveCharacterTextSplitter(
                            chunk_size=500, 
                            chunk_overlap=50,
                            add_start_index=True
                        )
                    
                    # Split the file content into raw string chunks and metadata
                    raw_chunks = splitter.create_documents([content])
                    
                    # 4. Enhance metadata with exact line numbers
                    for chunk in raw_chunks:
                        start_index = chunk.metadata.get("start_index", 0)
                        start_line, end_line = calculate_line_numbers(content, start_index, chunk.page_content)
                        
                        # Create the final LangChain Document object
                        doc = Document(
                            page_content=chunk.page_content,
                            metadata={
                                "file_path": relative_path,
                                "language": ext.lstrip("."),
                                "start_line": start_line,
                                "end_line": end_line
                            }
                        )
                        documents.append(doc)
                        
                except UnicodeDecodeError:
                    # Silently skip binary files that slipped past our extension filter
                    continue
                except Exception as e:
                    print(f"Warning: Failed to process {relative_path} - {e}")
                    
        return {
            "status": "success",
            "file_count": file_count,
            "chunk_count": len(documents),
            "documents": documents
        }
    except Exception as e:
        print(f"Error during ingestion: {e}")
        raise e


# --- Manual Test Block ---
if __name__ == "__main__":
    # Test with a lightweight repo first
    test_url = "https://github.com/fitzgen/mini-meta-git" 
    print(f"Starting ingestion test for {test_url}...")
    
    result = ingest_repository(test_url)
    
    print(f"\n--- Ingestion Complete ---")
    print(f"Files processed: {result['file_count']}")
    print(f"Chunks generated: {result['chunk_count']}")
    
    if result["documents"]:
        sample_doc = result["documents"][0]
        print(f"\nSample Metadata: {sample_doc.metadata}")
        print(f"Sample Content:\n{sample_doc.page_content[:200]}...")