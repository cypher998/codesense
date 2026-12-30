import os
# pyrefly: ignore [missing-import]
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
# pyrefly: ignore [missing-import]
from langchain_core.prompts import ChatPromptTemplate
# pyrefly: ignore [missing-import]
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# Initialize the HuggingFace Serverless Endpoint using Qwen Coder (Perfect for codebase analysis)
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if hf_token and not hf_token.startswith("hf_Your"):
    endpoint = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        task="conversational",
        max_new_tokens=512,
        temperature=0.1,
        huggingfacehub_api_token=hf_token
    )
    llm = ChatHuggingFace(llm=endpoint)
else:
    # Fallback to prevent crash if token is missing/placeholder during setup
    endpoint = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        task="conversational",
        max_new_tokens=512,
        temperature=0.1,
        huggingfacehub_api_token="mock-token"
    )
    llm = ChatHuggingFace(llm=endpoint)

# 1. Summarization Chain
def get_summarization_chain():
    """
    Creates and returns a chain that takes 'file_content' and returns a summary.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert software developer. Provide a clear, concise one-paragraph summary of the following source code file. Highlight its primary purpose, main functions or classes, and dependencies."),
        ("human", "Source Code:\n\n{file_content}")
    ])
    
    return prompt | llm | StrOutputParser()

def summarize_file_content(file_content: str) -> str:
    """
    Helper function to run the summarization chain on a string of file content.
    """
    if not hf_token or hf_token.startswith("hf_Your"):
        return "[Hugging Face API key missing or placeholder. Cannot generate summary.]"
    
    try:
        chain = get_summarization_chain()
        return chain.invoke({"file_content": file_content})
    except Exception as e:
        return f"[Failed to generate summary: {str(e)}]"

