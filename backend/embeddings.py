import os
# pyrefly: ignore [missing-import]
from langchain_community.vectorstores import FAISS
# pyrefly: ignore [missing-import]
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

# Load environment variables from the .env file
load_dotenv()

def create_and_save_index(documents, index_path="index/"):
    """
    Takes LangChain documents, embeds them using HuggingFace, and saves a local FAISS index.
    """
    if not documents:
        raise ValueError("No documents provided to embed. Ingestion may have failed.")
    
    print("Initializing HuggingFace Embeddings model (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print(f"Embedding {len(documents)} chunks and building FAISS index. This runs locally...")
    
    # Generate embeddings and create the vector store in memory
    vector_store = FAISS.from_documents(documents, embeddings)
    
    # Save the FAISS index (both vectors and metadata) to the local disk
    vector_store.save_local(index_path)
    
    print(f"Successfully saved FAISS index to {index_path}")
    return vector_store

# --- Manual Test Block ---
if __name__ == "__main__":
    # Import the ingestion function we just built
    from ingestion import ingest_repository
    
    test_url = "https://github.com/Parshuram02/Scan-To-Save" 
    print(f"Running full Day 1 Pipeline for: {test_url}")
    
    # 1. Run Ingestion
    result = ingest_repository(test_url)
    docs = result.get("documents", [])
    
    # 2. Run Embeddings
    if docs:
        create_and_save_index(docs)
        print("Pipeline complete! Verify that an 'index/' folder has been created.")
    else:
        print("No documents were generated. Cannot create vector index.")

