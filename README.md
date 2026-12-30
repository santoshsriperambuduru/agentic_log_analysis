# Request Log Analyst

A Streamlit assistant for investigating dataset edit/upload requests. It stores request logs and RAG text chunks in SQLite, persists their embeddings in a local Chroma vector database, uses hybrid retrieval for evidence, runs an MCP server against SQLite for exact request lookups and counts, and uses OpenAI to generate grounded answers from that context.

For an in-depth, file-by-file explanation of the implementation, see
[CODE_WALKTHROUGH.md](./CODE_WALKTHROUGH.md).
The walkthrough includes an [architecture block diagram](./CODE_WALKTHROUGH.md#architecture-block-diagram).

## Block diagram

### 1. How logs and solutions are indexed

```text
First app run
[Mock generator: 1,000 requests]
               |
               | inserts structured request rows
               v
        [SQLite: requests]
               |
               | create one log chunk for every request
               v
        [SQLite: rag_chunks]
            /          \
           / text       \ embed
          v              v
     [BM25 index]  [Chroma vector DB]
           \              /
            \            /
          [HybridRetriever]
          BM25 + vector similarity
               |
               v
        [RRF: up to 20 candidates] --> [Optional reranker: top 3]

Later: [User-verified fix OR LLM recommendation for failed/stuck request]
                                |
                                v
                    [save_solution(request_id, fix)]
                       /             |             \
                      v              v              v
           [requests.solution] [solution RAG] [long-term memory]
                                      |
                                      +--> retriever refresh
```

### 2. What happens when a user asks a question

```text
                         normal search
[User] -> [Streamlit UI] -> [RequestLogAgent] --search query--> [HybridRetriever]
                                  ^                                  |
                                  +--------- up to 3 RAG chunks ------+

                         conditional exact lookup
[RequestLogAgent] -> [MCP client] -> [MCP server] -> [SQLite: requests]
       ^                                                   |
       +-------------------- exact row/count --------------+

[Conversation history (shared SQLite)] \
[Long-term solution notes] --------+--> [Agent builds grounded context]
[RAG chunks and/or MCP result] ----/                 |
                                                    v
                                             [OpenAI API]
                                                    |
                                     generated answer + optional fix
                                                    |
                                                    v
                                        [Streamlit UI] -> [User]
```

The MCP branch is used for exact failure counts, and when a question names a
request ID that RAG did not find. The agent sends the question, selected
evidence, and memory context to OpenAI; a failed/stuck recommendation is
written back through the indexing flow above.

**Storage note:** SQLite stores request records and searchable RAG text; the
local Chroma database persists the embedding vectors. BM25 and vector search
run in the app and are combined with RRF. The current input is mock data seeded
on first run; real log ingestion would need an importer/event consumer.
Questions, selected evidence, and relevant conversation history are sent to
OpenAI for answer generation.

## What is included

- **Mock records:** first run seeds 1,000 deterministic request rows, including the three sample requests (`1`, `2`, `3`). Further startup does not overwrite existing data.
- **Structured RAG:** each request has its own `log` chunk with request ID, status, comments, dataset, user, and creation time. Verified/recommended resolutions are stored as request-linked `solution` chunks.
- **Hybrid retrieval:** BM25 rankings and Chroma vector-search results are fused with Reciprocal Rank Fusion. At most 20 fused candidates reach the reranker; the UI presents at most the top 3. Chroma persists vectors under `data/vector_store/` by default; set `VECTOR_DB_PATH` to choose another local folder. Sentence Transformers embedding and cross-encoder models load lazily from the local cache by default. If the embedding model is unavailable, an offline token/synonym semantic approximation and RRF-based ranking keep the app usable. Set `RAG_ALLOW_MODEL_DOWNLOADS=1` to allow first-use model downloads.
- **MCP database lookup:** the Streamlit app launches the local MCP stdio server for exact request-ID lookup, exact user-ID lookup, or failure counts. Both server and UI read the same SQLite database.
- **LLM response generation:** retrieved RAG chunks, conversation context, and any exact MCP result are sent to the OpenAI Chat Completions API. The model generates the user-facing answer and recommendations in JSON mode. Failed/stuck recommendations are saved as solution chunks for future requests. The default model is `gpt-4o-mini`; set `OPENAI_MODEL` to change it.
- **Data handling:** conversation messages are stored in the local SQLite database and shared across all app sessions (there is no login or per-user isolation). The user's question, relevant conversation history, and retrieved request context are sent to OpenAI for answer generation. Do not use this configuration for data that must remain local.
- **Memory and middleware:** full conversation history is persisted in SQLite and loaded into each new Streamlit session; the in-memory conversation middleware summarizes older turns and trims context to its token budget before each LLM call. **Clear shared conversation history** deletes the transcript for all sessions. Long-term solution notes are process-local and are reloaded from persisted solution RAG chunks. Memory is used to answer user questions, not to index logs.
- **Resolution feedback:** enter a verified solution in the UI to save it to the request and index it as a RAG chunk for future retrieval.

## Setup and run

Use Python 3.10 or newer. From this directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The app creates `data/requests.db` on startup; it stores requests, RAG text chunks, and shared conversation history. It creates `data/vector_store/` on the first semantic search after the embedding model loads. Model selection can be changed with `RAG_EMBEDDING_MODEL` and `RAG_RERANKER_MODEL`; set `RAG_ALLOW_MODEL_DOWNLOADS=1` to download missing models on first search. Embedding-model load failures use the built-in semantic fallback. Set `REQUESTS_DB_PATH` to use another SQLite file; the app passes that same path to the MCP subprocess. Set `VECTOR_DB_PATH` to override the local Chroma persistence folder.

Set your OpenAI API key in the root `.env` file before launching Streamlit:

```dotenv
OPENAI_API_KEY=your-openai-api-key
OPENAI_MODEL=gpt-4o-mini
```

The `.env` file is git-ignored. Never commit the API key or paste it into source files. If the key is missing or the API call fails, the UI shows an explicit error instead of silently returning a non-LLM answer.

Run the MCP server separately for MCP-compatible clients with:

```powershell
python -m log_rag.mcp_server
```

It uses stdio transport. The Streamlit app starts its own MCP subprocess automatically when using the database fallback.

## Example questions

- `What happened to request 1?` — reports the success status and logged details.
- `Why did request 2 fail?` — reports the out-of-memory log and recommends checking executor memory and shuffle/partition sizing. The recommendation is saved as a solution RAG chunk.
- `What happened to request 3?` — reports the pending same-dataset processing issue and recommends checking the lock holder.
- `How many requests failed for dataset rds_db.test1?` — asks the MCP database tool for an exact count.
- `How many requests failed?` — asks MCP for an exact global count.
- `Give all requests related to user u870931` — asks MCP for every SQLite row for that exact user ID and displays them in a table.
- `Show failed requests with executor memory issues` — retrieves the closest matching log chunks.

For a verified resolution, fill in **Record a resolution** with a request ID and solution. It becomes searchable immediately.

## Data model

`requests` is the structured source of truth. SQLite `rag_chunks` contains one `log:<request_id>` chunk per request, plus optional `solution:<request_id>` chunks. The `conversation_messages` table stores the full chat transcript shared across app sessions. Chroma stores the persistent embedding vectors keyed by RAG chunk IDs. Chunk metadata stores status, dataset, user, and timestamps as JSON, while searchable text carries the full request event. Both databases are local; the configured OpenAI API is used for answer generation.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests cover mock seeding, chunk-per-request indexing, exact failure counts, solution indexing, shared conversation persistence/clearing, LLM request construction, recommendation persistence, and memory summarization/trimming. MCP server wiring and Streamlit rendering are exercised by running the app; core tests use fakes for most MCP and LLM calls.
