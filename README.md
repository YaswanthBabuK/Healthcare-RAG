# Local RAG Chatbot with Ollama and Next.js

This project is a full-stack Retrieval-Augmented Generation (RAG) application that allows you to chat with a PDF document using locally-run, open-source models. It uses a Python backend for embeddings and Ollama to serve the generation model.

----

![RAG CHAT UI](https://drive.google.com/uc?export=view&id=1-n1KKSrUaGLcq98Trpn5FMYVrgqZx3Y8)


----


## ## Architecture
The application is composed of several key services that work together:

1.  **Next.js Frontend/Backend**: A web interface for the chat and an API route that orchestrates the RAG process.
2.  **Python Embedding API**: A simple Flask server that uses `sentence-transformers` to generate vector embeddings for text.
3.  **Ollama**: A service that runs the `gemma:2b` large language model locally for generating answers.
4.  **Supabase**: A PostgreSQL database with the `pgvector` extension to store and query the document embeddings.

### ### Data Flow
1.  A user sends a message from the **Next.js Frontend**.
2.  The **Next.js API route** receives the message.
3.  The API calls the **Python Embedding API** to turn the user's question into a vector.
4.  The API uses this vector to query the **Supabase** database and retrieve relevant document chunks.
5.  The API sends the original question and the retrieved chunks to the **Ollama** server.
6.  The `gemma:2b` model generates an answer, which is streamed back to the user.

---
## ## Key Technologies
* **Framework**: Next.js
* **Language**: TypeScript, Python
* **LLM Serving**: Ollama
* **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`
* **Generation Model**: `gemma:2b`
* **Database**: Supabase with pgvector
* **Python API**: Flask

---
## ## Setup and Installation

### ### Prerequisites
* Node.js (v20+)
* Python (v3.9+)
* Ollama ([Installation Guide](https://ollama.com/download))

### ### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd <your-repository-name>
```

### ### 2. Backend Setup (Python & Ollama)
**a. Install Python Dependencies**

Create a `requirements.txt` file in your main `RAG` folder with the following content:
```txt
Flask
sentence-transformers
numpy
```
Then, install the dependencies:
```bash
pip install -r requirements.txt
```

**b. Setup Ollama**
Once Ollama is installed, pull the `gemma:2b` model.
```bash
ollama pull gemma:2b
```

### ### 3. Database Setup (Supabase)
**a. Create a Supabase Project**
Go to [Supabase](https://supabase.com/) and create a new project.

**b. Create the Table and Functions**
In your Supabase project, go to the **SQL Editor** and run the following script to set up your table and search function.
```sql
-- Enable pgvector extension
create extension if not exists vector;

-- Create the table for document chunks
create table public.chunks (
  id bigserial primary key,
  doc_id text not null,
  chunk_index int not null,
  content text not null,
  metadata jsonb default '{}'::jsonb,
  embedding vector(384) -- Dimension for all-MiniLM-L6-v2
);

-- Create the similarity search function
create or replace function public.match_documents(
  query_embedding vector(384),
  match_count int default 5,
  filter jsonb default '{}'::jsonb
)
returns table (
  id bigint, doc_id text, chunk_index int,
  content text, metadata jsonb, similarity float
)
language plpgsql stable as $$
begin
  return query
  select
    c.id, c.doc_id, c.chunk_index, c.content, c.metadata,
    1 - (c.embedding <=> query_embedding) as similarity
  from public.chunks c
  where (filter = '{}'::jsonb) or (c.metadata @> filter)
  order by c.embedding <=> query_embedding
  limit match_count;
end;
$$;
```

### ### 4. Frontend Setup (Next.js)
**a. Install Node Dependencies**
```bash
npm install
```

**b. Create Environment File**
In the root of the Next.js project folder (`rag-chat`), create a file named `.env.local` and add your Supabase credentials:
```env
SUPABASE_URL="your_supabase_url_here"
SUPABASE_SERVICE_ROLE_KEY="your_supabase_service_role_key_here"
```

---
## ## Running the Project
You will need four separate terminals to run all the services.

### ### 1. Ingest Your Data
Before starting the main application, you need to process your PDF and load it into the database.
* Place your PDF (e.g., `human-nutrition-text.pdf`) in the main `RAG` folder.
* Run the Python ingestion script:
```bash
python ingest.py
```

### ### 2. Run the Services
**Terminal 1: Start Ollama**
(Ollama might already be running as a background service. If not, run:)
```bash
ollama serve
```

**Terminal 2: Start the Python Embedding API**
```bash
python embed_api.py
```

**Terminal 3: Start the Next.js App**
```bash
npm run dev
```

### ### 3. Use the Application
Open your browser to **http://localhost:3000** and start asking questions about your document!
