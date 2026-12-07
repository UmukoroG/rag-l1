# RAG Starter Kit

A beginner-friendly RAG (Retrieval-Augmented Generation) pipeline using LangChain, Pinecone, and OpenAI.

## What is RAG?

RAG combines document retrieval with AI generation. Instead of relying solely on an LLM's training data, RAG retrieves relevant documents from your own data and uses them to generate accurate, grounded answers.

## Project Structure

```
├── ingestion.py      # Load, chunk, embed, and store documents in Pinecone
├── main.py           # Query the vector store and generate answers
├── reactresearchdoc.txt  # Sample document to ingest
└── .env              # API keys (not committed)
```

## How It Works

1. **Ingestion** (`ingestion.py`):
   - Load document with `UnstructuredLoader`
   - Split into chunks with `CharacterTextSplitter`
   - Generate embeddings with OpenAI
   - Store vectors in Pinecone

2. **Querying** (`main.py`):
   - User asks a question
   - Retrieve top-k relevant chunks from Pinecone
   - Pass chunks + question to LLM
   - Return grounded answer

## Setup

1. **Install dependencies**
   ```bash
   uv sync
   ```

2. **Configure environment variables** in `.env`:
   ```
   OPENAI_API_KEY=your-openai-key
   PINECONE_API_KEY=your-pinecone-key
   INDEX_NAME=your-index-name
   ```

3. **Create Pinecone index** (1536 dimensions for OpenAI embeddings)

4. **Ingest documents**
   ```bash
   uv run python ingestion.py
   ```

5. **Run queries**
   ```bash
   uv run python main.py
   ```

## Key Concepts

| Concept | Description |
|---------|-------------|
| **Chunking** | Breaking documents into smaller pieces for better retrieval |
| **Embeddings** | Converting text to vectors that capture semantic meaning |
| **Vector Store** | Database optimized for similarity search |
| **Retriever** | Fetches relevant chunks based on query similarity |
| **LCEL** | LangChain Expression Language for composing chains |

## Learn More

- [LangChain Docs](https://python.langchain.com/)
- [Pinecone Docs](https://docs.pinecone.io/)
- [OpenAI Embeddings](https://platform.openai.com/docs/guides/embeddings)
