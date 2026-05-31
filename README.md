# Personalized Study Assistant (LangChain Edition)

A completely local, private RAG application powered by LangChain. It extracts text from uploaded PDFs using PyMuPDF, generates vector embeddings, stores them in FAISS, and maintains conversational memory using SQLite and LangChain's history-aware retrievers.

## Prerequisites

1. **Python 3.8+** installed on your system.
2. **Ollama** installed and running (`http://localhost:11434`).

## Step 1: Prepare Local Models in Ollama

Open your terminal and pull the exact models specified in the backend. 
*(Ensure your Ollama repository supports the specific `qwen3.5:4b` tag, otherwise use the closest available Qwen tag).*

```bash
ollama pull qwen3.5:4b
ollama pull gemma