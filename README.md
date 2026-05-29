# YouTube Chatbot

A RAG (Retrieval-Augmented Generation) chatbot that answers questions about any YouTube video using its transcript.

## How It Works

The pipeline follows the standard RAG architecture across three stages:

### 1. Indexing
- Fetches the video transcript using `youtube-transcript-api`
- Splits the transcript into overlapping chunks using `RecursiveCharacterTextSplitter` (chunk size: 1000, overlap: 200)
- Generates embeddings using HuggingFace's `all-MiniLM-L6-v2` model
- Stores embeddings in a **FAISS** vector store for fast similarity search

### 2. Retrieval
- Converts the user's question into an embedding
- Retrieves the most semantically relevant transcript chunks from the vector store

### 3. Generation
- Relevant chunks are passed as context to the LLM via a custom `PromptTemplate`
- **Llama 3.3 70B** (via Groq) generates a grounded answer strictly based on the retrieved context
- If the context is insufficient, the bot responds with "we don't know"

### The Chain
Built using LangChain's `RunnableParallel` and `RunnablePassthrough` — retrieval and question-passing happen in parallel before hitting the LLM, followed by a `StrOutputParser` for clean output.

```
User Question
     │
     ▼
RunnableParallel
 ├── retriever → format_docs → context
 └── RunnablePassthrough → question
     │
     ▼
PromptTemplate → LLM (Groq/LLaMA) → StrOutputParser
     │
     ▼
Answer
```

## Tech Stack

| Tool | Purpose |
|------|---------|
| `youtube-transcript-api` | Fetch video transcripts |
| `LangChain` | RAG pipeline orchestration |
| `HuggingFace (all-MiniLM-L6-v2)` | Text embeddings |
| `FAISS` | Vector store |
| `Groq + LLaMA 3.3 70B` | LLM for answer generation |
| `python-dotenv` | Environment variable management |

## Setup

1. Clone the repo and install dependencies:

```bash
pip install youtube-transcript-api langchain-community langchain-groq langchain-huggingface faiss-cpu tiktoken python-dotenv
```

2. Create a `.env` file and add your Groq API key:

```
GROQ_API_KEY=your_key_here
```

3. Open `youtubeChatbot.ipynb` and replace the `video_id` with any YouTube video ID:

```python
video_id = 'your_video_id_here'
```

4. Run all cells and start asking questions using:

```python
main_chain.invoke('Your question here')
```

## Limitations

- Only works with videos that have English captions enabled
- Answers are limited to what is discussed in the video
- No conversation memory — each question is independent
