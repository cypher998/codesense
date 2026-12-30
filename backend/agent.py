import os
from pathlib import Path
from dotenv import load_dotenv

# pyrefly: ignore [missing-import]
from langchain_classic.agents import AgentExecutor, create_react_agent
# pyrefly: ignore [missing-import]
from langchain_core.tools import tool
# pyrefly: ignore [missing-import]
from langchain_core.prompts import PromptTemplate
# pyrefly: ignore [missing-import]
from langchain_community.vectorstores import FAISS
# pyrefly: ignore [missing-import]
from langchain_huggingface import HuggingFaceEmbeddings
# pyrefly: ignore [missing-import]
from langchain_classic.memory import ConversationBufferWindowMemory

# Import chains
from chains import llm, summarize_file_content

load_dotenv()

# We will cache the cloned repository inside a folder named 'cloned_repo'
REPO_CACHE_DIR = Path("cloned_repo")

# Global dict to store memory for each session
session_memories = {}

def get_session_memory(session_id: str) -> ConversationBufferWindowMemory:
    """
    Returns or creates a ConversationBufferWindowMemory for a session.
    Keeps the last 6 turns (k=6) in memory.
    """
    if session_id not in session_memories:
        session_memories[session_id] = ConversationBufferWindowMemory(
            k=6,
            memory_key="chat_history",
            return_messages=False # Plain text history for ReAct agent prompt
        )
    return session_memories[session_id]

# --- Defining Tools ---

@tool
def search_codebase(query: str) -> str:
    """
    Performs a semantic search on the codebase. Returns the top 5 most relevant code chunks with their file path, start line, and end line.
    Use this tool to find where specific functions, classes, logic, or variables are located.
    """
    try:
        # Load the FAISS index using local HuggingFace Embeddings
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vector_store = FAISS.load_local("index", embeddings, allow_dangerous_deserialization=True)
        
        # Search the database
        docs = vector_store.similarity_search(query, k=5)
        
        results = []
        for i, doc in enumerate(docs):
            file_path = doc.metadata.get("file_path", "unknown")
            start_line = doc.metadata.get("start_line", "?")
            end_line = doc.metadata.get("end_line", "?")
            
            results.append(
                f"Result {i+1}:\n"
                f"File: {file_path} (Lines {start_line}-{end_line})\n"
                f"Content:\n{doc.page_content}\n"
                f"{'-'*40}"
            )
        
        return "\n".join(results) if results else "No relevant code chunks found."
    except Exception as e:
        return f"Error searching codebase index: {str(e)}"

@tool
def get_file_content(filepath: str) -> str:
    """
    Reads and returns the complete source code content of a file from disk.
    Use this tool when you need to inspect the full file context or see import statements, dependencies, and structure.
    """
    # The file path is relative to the cloned repository
    target_path = REPO_CACHE_DIR / filepath
    
    if not target_path.exists():
        return f"Error: File '{filepath}' does not exist in the repository."
    
    try:
        with open(target_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {str(e)}"

@tool
def summarize_file(filepath: str) -> str:
    """
    Runs an AI summarization chain on a single file to get a concise explanation of its purpose, classes/functions, and dependencies.
    """
    content = get_file_content(filepath)
    if content.startswith("Error:"):
        return content
        
    return summarize_file_content(content)

# Export tools list
tools = [search_codebase, get_file_content, summarize_file]

# --- ReAct Agent Prompt Template ---
# Standard LangChain ReAct template customized for Code Q&A with system rules
react_prompt_template = """You are a senior full-stack developer and codebase analysis agent. You answer questions about the current codebase.

To answer accurately, you must always cite your sources by mentioning the file path and line numbers when referring to code (e.g. "auth.py lines 10-25").

You have access to the following tools:

{tools}

To use a tool, please use the following format:

Thought: Do I need to use a tool? Yes
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action

When you have a response to say to the Human, or if you do not need to use a tool, you MUST use the format:

Thought: Do I need to use a tool? No
Final Answer: [your detailed response with citations]

Previous conversation history:
{chat_history}

Human: {input}

Thought: {agent_scratchpad}"""

def run_agent_query(question: str, session_id: str) -> dict:
    """
    Runs the LangChain ReAct agent for a given question and session ID.
    Returns a dictionary containing the answer and sources extracted.
    """
    # 1. Fetch memory for this session
    memory = get_session_memory(session_id)
    
    # 2. Setup prompt and agent
    prompt = PromptTemplate.from_template(react_prompt_template)
    
    # Create the agent
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
    
    # Create the executor
    agent_executor = AgentExecutor(
        agent=agent, 
        tools=tools, 
        verbose=True, 
        handle_parsing_errors=True,
        max_iterations=10
    )
    
    # 3. Load conversation history
    vars_in = memory.load_memory_variables({})
    chat_history_str = vars_in.get("chat_history", "")
    
    # 4. Invoke agent
    try:
        response = agent_executor.invoke({
            "input": question,
            "chat_history": chat_history_str,
            "agent_scratchpad": ""
        })
        
        answer = response.get("output", "")
        
        # Save exchange to memory
        memory.save_context({"input": question}, {"output": answer})
        
        return {
            "answer": answer,
            "status": "success"
        }
    except Exception as e:
        return {
            "answer": f"An error occurred while executing the query agent: {str(e)}",
            "status": "error"
        }
