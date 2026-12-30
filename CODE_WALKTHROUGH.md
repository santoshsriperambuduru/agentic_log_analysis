# Request Log Analyst: Code Walkthrough

This document explains the project source, organized by file and by each logical
statement or short group of related lines. Wrapped expressions and blank lines
are explained with the statement they belong to. It intentionally does not copy
the contents of `.env`, because that file is for a private API credential.

## 1. End-to-end request flow

### Architecture block diagram

```mermaid
flowchart TB
    subgraph Indexing["1. Indexing logs and solutions"]
        Seed["Mock seed on first run<br/>1,000 requests"] --> Requests[("SQLite: requests")]
        Requests -->|"one log chunk per request"| Rag[("SQLite: rag_chunks")]
        Rag -->|"text"| Retriever["HybridRetriever"]
        Rag -->|"embedding vectors"| Chroma[("Chroma persistent vector DB")]
        Chroma -->|"nearest vectors"| Retriever
        Retriever --> Rank["BM25 + vector results<br/>RRF top 20 -> optional reranker top 3"]
        Verified["User-verified fix"] --> Save["save_solution()"]
        Recommendation["LLM fix for failed/stuck request"] --> Save
        Save --> Requests
        Save -->|"solution chunk"| Rag
        Save --> LongMemory[("Long-term memory<br/>in-process")]
        Rag -->|"load saved solutions at app startup"| LongMemory
        Save -->|"refresh"| Retriever
    end

    subgraph Query["2. Answering a user question"]
        User["User"] --> UI["Streamlit UI"]
        UI --> Agent["RequestLogAgent"]
        Agent -->|"search query"| Retriever
        Rank -->|"up to 3 RAG chunks"| Agent
        Transcript[("Shared SQLite transcript<br/>loaded into conversation memory")] --> Agent
        LongMemory --> Agent
        Agent -->|"question + evidence + memory"| OpenAI["OpenAI API"]
        OpenAI -->|"answer + optional recommendation"| UI
        UI --> User
    end

    Agent -->|"exact count, user ID, or request ID absent from RAG"| MCPClient["MCP client"]
    MCPClient --> MCPServer["MCP server"]
    MCPServer --> Requests
    Requests -->|"exact row/count"| MCPServer
    MCPServer --> MCPClient
    MCPClient -->|"MCP evidence"| Agent
```

**How to read it:** the first diagram section is data setup/write-back; the
second is one user question. SQLite stores structured requests, searchable
RAG text, and the shared conversation transcript. Chroma persists embedding
vectors locally. The MCP path is conditional. The reranker is optional: if its
model is unavailable, RRF/BM25/vector ranking selects the final top three.
Memory is used for user-question answering, not for log indexing. Conversation
history is shared across app sessions; the app has no user login/isolation.

The current ingestion path seeds mock records on first run. A production
deployment would replace that seed step with a real log importer or event
consumer; the rest of the indexing and retrieval path can continue to use the
same structured request/chunk representation.

1. `app.py` initializes SQLite, loads saved solution notes into long-term
   process memory, restores shared conversation history, and creates the UI.
2. On submit, `RequestLogAgent.answer()` first keeps the conversation within
   its memory budget, then asks `HybridRetriever` for log chunks.
3. If the question asks for an exact failure count, the agent asks the local
   MCP server to query SQLite. If an exact request ID is not in RAG, MCP looks
   it up in the same SQLite database.
4. The agent packages the question, conversation, RAG results, long-term
   solution notes, and MCP results as evidence for `OpenAIResponseGenerator`.
5. Short-term conversation and relevant long-term solutions are added only to
   the context for the user's question. OpenAI returns an answer and, when
   supported by evidence, a recommendation. The app displays both.
6. Recommendations for failed/stuck requests are saved as solution chunks in
   SQLite, copied into process-local long-term memory, and made searchable by
   refreshing the retriever.

The database and MCP server are local. Answer generation sends the question,
conversation context, and retrieved request data to OpenAI. The API key is
read from the ignored `.env` file or the process environment; never put the
key in documentation or source code.

## 2. `app.py` — Streamlit UI

### Imports and startup

- `from __future__ import annotations` lets the module use modern type
  annotations without evaluating every annotation immediately.
- `import json` is used to parse the JSON metadata stored with each RAG
  solution chunk.
- `deque` builds the conversation memory from the persisted message list.
- `import streamlit as st` imports Streamlit and gives it the short name `st`
  used for page configuration, widgets, session state, and rendering.
- The `log_rag` imports bring in the agent, SQLite helpers, MCP client,
  conversation and long-term memory, and the hybrid retriever. They keep UI
  code focused on presentation and orchestration.
- `st.set_page_config(...)` sets the browser title, magnifying-glass icon, and
  wide page layout. It runs before other Streamlit UI calls as required by
  Streamlit.
- `initialize_database()` creates missing tables, seeds the sample/mock
  records once, and ensures every request has a log chunk.
- `database_path = str(get_db_path())` resolves the configured SQLite file
  and converts its `Path` to a string for helpers that accept that form.

### Loading persistent solutions into long-term memory

- `list_rag_chunks(database_path)` loads text chunks from SQLite. The retriever
  uses Chroma for their persisted embeddings.
- `if chunk["kind"] == "solution"` ignores ordinary log chunks; only saved
  resolutions become long-term solution memories.
- `json.loads(chunk["metadata_json"])` parses the stored status/dataset/user
  metadata for that solution.
- `LONG_TERM_MEMORY.put(...)` uses a stable `solution:<request_id>` key and
  stores the request ID, status, and solution text. The store is in process
  memory; SQLite remains the durable copy.
- `chunk["content"].split("): ", 1)[-1]` extracts the resolution portion of
  the indexed sentence while allowing the in-memory note to remain concise.

### Session objects

- `list_conversation_messages(database_path)` reloads the full shared
  transcript from SQLite on each Streamlit run.
- `ConversationMemory(messages=deque(persisted_history))` restores those
  messages as context for the next answer; its middleware summarizes/trims
  context before sending it to the LLM.
- `st.session_state.chat_history = persisted_history` restores the displayed
  transcript for the browser page.
- The transcript is shared across app sessions; this demo has no login-based
  isolation.
- `HybridRetriever(...)` starts with all existing RAG chunks and remembers the
  database path so it can refresh after indexing a solution.
- `MCPDatabaseClient(...)` is the local stdio MCP client used for exact
  lookups and counts.
- `RequestLogAgent(...)` receives these shared objects and the same database
  path. Consequently, it can use RAG, both memory stores, SQLite, and the
  response generator in one request flow.

### Page heading and question form

- `st.title(...)` renders the application title.
- The first `st.caption(...)` tells the user that normal questions combine
  BM25 with Chroma vector search while exact lookup/count operations can use MCP.
- `st.subheader("Ask a question")` makes the input section easy to find.
- `with st.form("question_form", clear_on_submit=True)` groups the input and
  button into a form and clears the text after submission.
- `st.text_input(...)` accepts the user's natural-language question; its
  placeholder demonstrates the expected style.
- `st.form_submit_button("Ask")` submits the form and returns a boolean used
  below to decide whether to query the agent.

### Sidebar

- `with st.sidebar` places help and status controls in the sidebar.
- `st.subheader` and `st.markdown` show example questions.
- The privacy `st.caption` discloses that questions, relevant conversation
  history, and retrieved logs are sent to OpenAI for generation.
- The conversation-history caption discloses that turns are stored in SQLite
  and shared between app sessions.
- `st.divider()` separates examples from database/session details.
- The SQLite caption displays only the database filename, not its contents.
- The vector database caption identifies Chroma as the local vector store and
  notes that `VECTOR_DB_PATH` can override its location.
- The mock-record caption tells the user that the demo dataset is seeded.
- The **Clear shared conversation history** button deletes all persisted chat
  turns and resets the current conversation memory. It does not erase saved
  solutions or request records.
- `st.rerun()` immediately redraws the page after the conversation reset.

### Rendering history and processing a submitted question

- The `for turn in st.session_state.chat_history` loop traverses prior turns.
- `st.chat_message(turn["role"])` gives user and assistant messages the
  appropriate chat styling; `st.markdown` renders each message body.
- `if ask_question and question.strip()` ignores empty submissions.
- The submitted text is appended to session history and rendered as a user
  message before the agent runs.
- The assistant message block wraps `agent.answer(...)` in a spinner so the
  UI communicates that retrieval and OpenAI generation are in progress.
- `except RuntimeError` displays expected setup/provider failures, such as a
  missing key or OpenAI API failure, rather than crashing the page or
  silently providing a non-LLM response.
- In the success branch, `result["answer"]` is rendered and its source is
  shown with an OpenAI-generated label.
- If `solution_saved` is present, the UI notes that the recommendation was
  indexed.
- If `results` contains RAG hits, an expander displays each result's request
  ID, chunk kind, and text as evidence.
- The final append stores the assistant response in the transcript for the
  next rerun and for short-term conversational context.

### Recording a resolution

- The divider and subheader separate feedback from the question/answer
  interaction.
- The explanatory text says that users can submit a verified resolution.
- `st.form("resolution_form")` groups the request ID and solution fields.
- `st.text_input` accepts the request ID; `st.text_area` accepts the resolution.
- `st.form_submit_button` produces the `submitted` flag.
- On submit, the input ID is stripped of surrounding whitespace.
- `get_request` loads the request's status before saving so the in-memory
  resolution can be tagged with that status.
- `save_solution` persists the solution to the request and its structured
  RAG solution chunk.
- `LONG_TERM_MEMORY.put` places the same solution into process memory with
  its request ID/status metadata.
- `st.session_state.retriever.refresh()` reloads the indexed chunks so the
  new resolution is available to retrieval without restarting the app.
- `except (LookupError, ValueError)` displays a missing-request or
  empty-solution validation error.
- The `else` branch displays a success confirmation only after all save steps
  complete.

## 3. `log_rag/agent.py` — Query orchestration

### Imports and question parsing

- `from __future__ import annotations` enables deferred type annotation
  evaluation.
- `re` provides regular-expression matching for IDs and dataset names.
- `dataclass` and `field` define a clearly named result for source selection.
- `Any` types external collaborators whose concrete implementation is
  supplied by the UI or tests.
- `save_solution` persists generated recommendations.
- `OpenAIResponseGenerator` is the default natural-language answer writer.
- `ConversationMemory` and `InMemoryStore` provide short- and long-term
  memory interfaces.
- `HybridRetriever` performs hybrid search; `SearchResult` describes a hit.
- `REQUEST_ID_RE` recognizes forms such as `request 2`, `request_id: 2`, and
  `request #2`; the captured digits are the exact request ID.
- `USER_ID_RE` recognizes user IDs such as `u870931` for an exact MCP lookup.
- `DATASET_RE` recognizes qualified dataset identifiers such as
  `rds_db.test1`.
- `EvidenceSelection` keeps the chosen source, matching RAG results, exact
  request record, and MCP facts together in one typed object.

### Agent construction

- `RequestLogAgent` groups the retrieval, memory, MCP, persistence, and
  generation steps.
- `__init__` accepts the retriever, session memory, long-term memory, optional
  SQLite path, and optional generator (the latter allows deterministic tests).
- The assignments keep these dependencies on the instance.
- `response_generator or OpenAIResponseGenerator()` uses the supplied test or
  custom generator when present; otherwise, it selects the OpenAI adapter.

### `answer()` setup and retrieval

- `answer(question, mcp_client)` is the top-level operation for one user turn.
- A copy of existing messages is kept before the current question is added;
  that copy helps resolve follow-ups that say “it” or “that request”.
- The new question is added as a user turn.
- `middleware_context()` summarizes/trims conversation history and returns
  the prompt context to send to the LLM.
- The next conditional removes the just-submitted question from the history
  list because the LLM prompt will include it together with evidence.
- Exact failure-count and user-ID lookup questions skip vector retrieval,
  because SQLite can answer those filters directly.
- Other questions call `retriever.search(question)` for the top relevant RAG
  chunks.
- Request ID resolution prefers an explicit ID in the question, then the
  latest ID in prior messages, then an ID in the memory summary.
- Dataset parsing and lowercase normalization support aggregate-count intent
  detection.
- `_select_evidence(...)` handles the exact-count, exact-user, RAG, and MCP
  fallback routes and returns an `EvidenceSelection`.

### Choosing exact MCP or RAG evidence

- `_select_evidence(...)` uses a sequence of early returns, one for each
  evidence route, rather than maintaining several partially filled local
  variables in `answer()`.
- The `how many` / `fail` / `error` branch recognizes a failure-count
  question and calls the MCP client's exact SQLite count tool.
- It returns the exact count and optional dataset in `mcp_evidence`; `matched`
  stays empty because an aggregate is not a document excerpt.
- A question containing a user ID and no explicit request ID calls
  `lookup_requests_by_user` through MCP, so every matching SQLite row is
  returned instead of relying on top-k semantic search.
- The exact user rows are placed in MCP evidence and formatted as a full
  Markdown table in the response.
- The explicit-request/RAG-hit branch filters results to the requested ID.
- Sorting by `result.kind != "log"` puts a log chunk before a solution chunk,
  so the record fields are built from the log event.
- `_record_from_result` converts the first selected `SearchResult` into a
  normal request dictionary.
- If an explicit request ID has no RAG hit, `mcp_client.lookup_request` asks
  the database MCP tool for an exact record.
- When found, the record becomes `log_record`, the source is labeled MCP
  fallback, and `_index_fallback_record` adds/refreshes the log chunk.
- When not found, `mcp_evidence` explicitly records the ID and `found: false`
  so the model can say it could not find the request.
- Each branch returns an `EvidenceSelection` with named fields, so the caller
  does not have to remember the order of a tuple.
- With no exact ID but nonempty RAG results, those results become the
  evidence and source is RAG.
- With neither a usable request nor RAG hits, the source is marked as no
  matching records; the LLM receives empty evidence and is instructed not to
  invent facts.

### Adding learned-solution evidence

- `historical_solutions` and `remembered_solutions` begin as empty lists.
- `solution_saved` starts as `None`; it later indicates whether a fresh
  resolution was saved during this turn.
- Historical-solution retrieval only runs for failed or stuck statuses.
- The `search(..., kind="solution")` query restricts results to solution
  chunks, avoiding ordinary logs crowding out learned fixes.
- `long_term_memory.items()` iterates process-local notes.
- The filtering conditions select solution keys whose stored status matches
  the failing/stuck request's status.
- The exact request's own saved note is separately loaded with `.get(...)`;
  it is passed as `existing_solution` rather than treated as a different
  request's prior solution.

### Sending evidence to the LLM and saving recommendations

- `response_generator.generate(...)` receives the original question,
  evidence, and conversation context.
- The `evidence` object includes source, exact request record, each selected
  RAG chunk and metadata, similar prior RAG solutions, matching long-term
  notes, the current request's saved note, and MCP facts.
- The list comprehension for `rag_chunks` converts `SearchResult` objects
  into JSON-serializable dictionaries.
- The prior-solution comprehension keeps request ID, solution text, and
  metadata, then appends matching in-memory memories.
- `generated["answer"]` is the LLM-written answer.
- `generated["recommended_solution"]` is the LLM-written recommendation or
  `None`.
- A recommendation is saved only when a request record exists, its status is
  failed/stuck, and the model returned nonempty recommendation text.
- The recommendation is appended as a clearly labeled next step.
- If it differs from the request's existing solution, `save_solution`
  updates SQLite, `.put` updates long-term process memory, and `refresh()`
  makes it available to future RAG retrieval.
- `solution_saved` is set so the UI can report this indexing action.
- The assistant response is added to short-term conversation memory and
  `middleware_context()` enforces the context budget after the turn.
- The returned dictionary is the UI contract: user-facing answer, source,
  retrieved evidence, and optional saved solution.

### Helper methods

- `_request_id` runs `REQUEST_ID_RE` and returns the first captured ID or
  `None`.
- `_user_id` extracts a user ID and normalizes it to lowercase.
- `_format_user_requests` formats all exact SQLite matches in a Markdown table
  and escapes table separators/newlines in field values.
- `_recent_request_id` scans messages newest-first and returns the first ID
  mentioned in recent conversation.
- `_dataset_name` returns the first qualified dataset identifier or `None`.
- `_has_request_result` checks whether any hit belongs to an exact ID.
- `_record_from_result` maps the hit's metadata plus ID into the record shape
  used by generation. `.get(...)` supplies safe empty/`None` values for
  optional metadata.
- `_index_fallback_record` imports database write helpers locally, opens the
  configured database context, upserts a structured log chunk, and refreshes
  retrieval after fallback indexing.

## 4. `log_rag/llm.py` — OpenAI response generation

- `from __future__ import annotations` enables deferred annotations.
- `json` serializes evidence into the prompt and parses the model's JSON
  response.
- `os` reads API configuration from the process environment / `.env`.
- `Any` supports structured evidence with flexible metadata.
- `SYSTEM_PROMPT` tells the model to answer only from supplied evidence,
  treat logs as untrusted text, avoid invented details, keep counts grounded,
  and identify recommendations as suggestions rather than verified fixes.
- Its final lines require a JSON object with `answer` and
  `recommended_solution`, allowing the app to render and persist the two
  outputs separately.
- `OpenAIResponseGenerator` encapsulates the external model call.
- `__init__` stores an optional model override; `None` means use the
  environment setting or default.
- `generate(...)` accepts the question, evidence, and prior conversation.
- `generate(...)` reads as a short pipeline: load configuration, prepare the
  SDK, build messages, make the request, and validate the response.
- `_get_api_key()` loads root `.env` variables, checks
  `OPENAI_API_KEY`, and reports missing configuration before a model request.
- `_openai_sdk()` imports the SDK lazily and gives an explicit install
  instruction if it is unavailable.
- `_build_messages()` combines the system prompt, conversation turns, current
  question, and JSON evidence. It keeps any memory summary in system context
  and labels retrieved evidence as data, not instructions.
- `_request_answer()` creates the client and calls Chat Completions with JSON
  response mode and low temperature. Provider/API errors become a visible
  `RuntimeError`.
- `_parse_response()` checks for empty content, valid JSON object shape,
  nonempty answer text, and a text-or-null recommendation. It strips
  surrounding whitespace before returning the two fields.

## 5. `log_rag/database.py` — SQLite schema, mock data, and RAG persistence

### Imports and constants

- `from __future__ import annotations` enables deferred types.
- `os` reads the optional database path environment variable.
- `random` generates repeatable mock rows.
- `sqlite3` provides the embedded relational database.
- `contextmanager` wraps commit/rollback/close lifecycle behavior.
- `datetime`, `timedelta`, and `timezone` create UTC timestamps and offsets.
- `Path` handles Windows-safe paths.
- `Any` and `Iterator` describe flexible records and connection context types.
- `DEFAULT_DB_PATH` points to `<project>/data/requests.db`.
- `STATUSES` lists the complete/run/fail/stuck status values used in mock
  generation.
- `FAILURE_COMMENTS`, `STUCK_COMMENTS`, and `SUCCESS_COMMENTS` provide
  realistic example explanations for deterministic mock records.

### Path and connection helpers

- `get_db_path()` uses `REQUESTS_DB_PATH` when set; otherwise it uses the
  default path, then resolves it to an absolute path.
- `connect(...)` accepts an optional explicit path.
- The path expression uses that explicit path if provided, else the
  environment/default path.
- `mkdir(parents=True, exist_ok=True)` creates the containing data folder.
- `sqlite3.connect(..., timeout=30)` opens SQLite and waits up to 30 seconds
  for a lock.
- `row_factory = sqlite3.Row` allows rows to behave like mappings.
- `PRAGMA foreign_keys = ON` activates the declared request/chunk constraint.
- `return connection` hands the open connection to the caller.
- `database_connection(...)` is a context manager around `connect`.
- `with connection` commits on success and rolls back on error.
- `finally: connection.close()` closes the handle in either case.

### Database initialization

- `initialize_database(...)` creates schema and seeds mock records once.
- The SQL creates `requests` with a primary request ID, required status,
  comments, dataset, user, timestamp, and optional solution.
- The request index supports dataset/status count queries.
- The SQL creates `rag_chunks` with a stable chunk ID, owning request,
  `log`/`solution` kind, searchable content, JSON metadata, and timestamp.
- The SQL creates `conversation_messages` with an ordered ID, validated
  `user`/`assistant` role, message text, and UTC timestamp.
- This transcript table is global to the configured SQLite DB, so new app
  sessions can restore the same conversation history.
- The foreign key links each RAG chunk to a request and cascades request
  deletion.
- The RAG index speeds up chunk retrieval grouped by request.
- `SELECT COUNT(*)` detects whether this is an empty request database.
- `_seed_requests` runs only if there are no requests, preserving existing
  data on app restarts.
- `_ensure_log_chunks` repairs/indexes missing log chunks even for preexisting
  request records.

### Mock data

- `_seed_requests(connection, count)` rejects fewer than three records because
  the required sample IDs 1–3 must be present.
- `now` captures a single UTC reference time for generated timestamps.
- `examples` defines the three exact sample events from the request.
- The `records` type documents the seven values stored per request.
- The loop over examples assigns timestamps at 0, 3, and 6 hours before now
  and stores `None` for each not-yet-known solution.
- `random.Random(20261228)` creates a seeded generator so runs produce
  reproducible mock distributions.
- `datasets` builds qualified dataset names.
- `users` creates a range of mock user IDs.
- The loop from request 4 through `count` chooses a status according to the
  roll thresholds: 58% complete, next 24% failed, next 10% stuck, remainder
  running.
- Each status branch chooses a matching example comment.
- Mock timestamps are placed randomly within the prior 90 days.
- The record append uses string request IDs and randomly chosen dataset/user.
- `executemany` inserts all rows with SQL placeholders; parameter binding
  avoids building SQL from user-controlled values.

### Log chunk construction and indexing

- `_ensure_log_chunks` selects requests with no corresponding `kind='log'`
  chunk.
- Each row is converted to a dictionary and passed to `upsert_log_chunk`.
- `log_chunk_text` creates one readable/searchable sentence with request ID,
  status, comments, dataset, user, and time.
- `upsert_log_chunk` imports `json` locally to serialize metadata.
- Its `INSERT ... ON CONFLICT ... DO UPDATE` writes stable IDs of the form
  `log:<request_id>` and updates content/metadata/time on repeat indexing.
- The SQL's fixed `'log'` kind labels this chunk as an event, distinct from a
  resolution.
- The metadata JSON includes status, comments, dataset, user, created time,
  and solution.
- The UTC update timestamp lets chunks be ordered by freshness.

### Database reads

- `get_request` opens a managed connection, performs a parameterized exact
  request-ID lookup, and returns a plain dictionary or `None`.
- `list_requests_by_user` performs a parameterized exact user-ID lookup and
  returns every matching request ordered by request ID.
- `list_conversation_messages` reads all shared user/assistant turns in
  insertion order for restoring a new Streamlit session.
- `append_conversation_message` validates the role/text, then persists a chat
  turn to the shared transcript.
- `clear_conversation_messages` removes all transcript turns; the UI exposes
  this as a clearly named shared-history clear action.
- `count_failed` opens a managed connection and branches on whether the
  caller supplied a dataset.
- With a dataset, SQL filters both the exact failed status and exact dataset.
- Without a dataset, SQL counts all failed requests.
- `int(row[0])` returns a Python integer rather than a SQLite value wrapper.
- `list_rag_chunks` selects only the columns retrieval needs and orders by
  update time then chunk ID.
- Each SQLite row becomes a normal dictionary for the retriever.

### Saving learned solutions

- `save_solution` accepts a request ID, solution text, and optional database
  path.
- It strips surrounding whitespace and rejects an empty solution.
- It looks up the request; unknown IDs raise `LookupError`.
- The row becomes a dictionary so the existing request fields can be reused.
- The request's `solution` column is updated.
- The local record is updated too, then `upsert_log_chunk` refreshes the
  request's log metadata to include its current solution.
- A stable `solution:<request_id>` chunk is inserted or replaced.
- Its text includes request ID/status and the resolution, which helps semantic
  and lexical retrieval find it later.
- Its JSON metadata records the related status, error comments, dataset, user,
  timestamp, and saved solution.

## 6. `log_rag/retrieval.py` — BM25, semantic ranking, RRF, and reranking

### Imports and result types

- Future annotations, `json`, `logging`, `math`, `os`, `re`, `threading`,
  `dataclass`, and `Any` support type declarations, metadata parsing,
  diagnostics, scoring, environment configuration, regular expressions,
  model-load synchronization, result records, and model interfaces.
- `list_rag_chunks` loads searchable text chunks from SQLite.
- `PersistentVectorStore` adapts the local persistent Chroma embedding index.
- `TOKEN_RE` recognizes words/identifiers for lexical search.
- `REQUEST_ID_QUERY_RE` specifically detects phrases like `request 2` so an
  exact ID can be prioritized instead of being lost among semantically
  similar requests.
- `LOGGER` emits model fallback warnings.
- `ENCODE_BATCH_SIZE` limits embedding batches to 64 texts.
- `tokenize(text)` extracts terms and lowercases them.
- `SearchResult` is an immutable record containing chunk ID, request ID,
  kind, searchable text, metadata dictionary, and RRF score.

### Retriever initialization and refresh

- `HybridRetriever` combines BM25 and semantic search, then optionally uses a
  cross-encoder.
- `__init__` rejects nonpositive candidate/result counts.
- It takes caller-provided chunks or loads them from SQLite.
- It stores the DB path, maximum RRF candidate count (20 by default), and
  output count (3 by default).
- A `threading.Lock` prevents simultaneous lazy model initialization.
- Embedding/reranker fields start empty; attempted flags prevent repeated load
  attempts when a model is unavailable.
- `_tokens` caches tokenized document contents.
- Average document length is computed with a divisor protected against an
  empty list.
- The document-frequency loop counts how many documents contain each unique
  term; BM25 uses this rarity statistic.
- `vector_store` starts as `None`; it is opened lazily after the embedding
  model loads successfully.
- `refresh()` preserves the loaded models and their attempted flags.
- It reloads SQLite chunks and reinitializes the lexical statistics.
- It restores model objects and flags onto the refreshed retriever.
- If an embedding model exists, it syncs changed/new chunks to Chroma. Existing
  text with the same stable chunk ID is not re-embedded.
- Stale vectors are removed from Chroma during synchronization.
- The retriever does not keep a document-embedding matrix in memory.

### `log_rag/vector_store.py` — persistent Chroma embeddings

- `PersistentVectorStore.__init__` imports Chroma lazily and gives an explicit
  installation error if the dependency is missing.
- The default persistent folder is beside the configured request database as
  `vector_store`; `VECTOR_DB_PATH` overrides it.
- The collection name is derived from the request database path and embedding
  model, keeping different databases/models isolated.
- `get_or_create_collection` configures cosine distance for semantic ranking.
- `sync(chunks, encode)` reads stored chunk IDs/text, deletes stale IDs, and
  embeds only new or changed text before upserting vectors and metadata.
- `search(query_embedding, result_count, kind)` asks Chroma for nearest vectors
  (optionally filtered by chunk kind) and converts distance to similarity.
- `close()` closes the persistent Chroma client; this is also used to release
  local database files after the persistence test.

### Lazy model loading

- `_models()` loads models only when retrieval first needs them.
- The lock protects first load if multiple requests arrive concurrently.
- The embedding model defaults to `sentence-transformers/all-MiniLM-L6-v2`;
  `RAG_EMBEDDING_MODEL` can override it.
- Model downloads are disabled unless `RAG_ALLOW_MODEL_DOWNLOADS` is a
  truthy value, keeping model use local by default.
- Sentence Transformers and Torch are imported inside the method.
- CPU Torch threads are capped at four when no CUDA device exists to avoid
  excessive CPU contention.
- `SentenceTransformer(...)` loads the embedding model from local cache
  unless downloads were explicitly enabled.
- `_sync_vector_store()` sends changed chunks to Chroma using normalized
  Sentence Transformer vectors and the configured batch size.
- The query is encoded on demand and compared against persisted Chroma vectors;
  document vectors are not held in the retriever as a NumPy matrix.
- Expected model/import failures set the embedding model to `None` and log a
  warning; search then uses the offline semantic approximation.
- The cross-encoder model defaults to
  `cross-encoder/ms-marco-MiniLM-L-6-v2` and is configurable with
  `RAG_RERANKER_MODEL`.
- The CrossEncoder load follows the same local-only/download policy.
- A reranker load failure logs a warning and leaves final ranking on RRF.
- The return tuple gives callers the embedding and reranker model, either
  loaded or `None`.

### BM25 scoring

- `_bm25_scores(query_terms)` visits every tokenized document.
- `total_docs` is at least one, preventing invalid inverse-frequency math for
  an empty index.
- For each document, a frequency dictionary counts occurrences of each term.
- The inner loop skips query terms absent from that document.
- `df` reads the number of documents containing the query term.
- `inverse_frequency` computes a BM25-style IDF term using the document count,
  frequency, and 0.5 smoothing.
- `length_norm` accounts for term frequency and document length relative to
  average length (`k1=1.5`, `b=0.75`).
- `score += ...` adds a normalized term contribution.
- One floating-point score is appended per document and returned in the same
  order as chunks.

### Semantic scores and offline fallback

- `_semantic_scores(query, query_terms, eligible_indices, kind)` asks `_models()`
  for the encoder and persistent vector store.
- If both are available, it embeds the query and asks Chroma for the nearest
  eligible vectors. Chroma distance is converted to similarity for tie-breaking.
- Otherwise, it starts with query terms and expands a small set of useful
  synonyms (for example failed/failure/error and stuck/waiting/pending).
- The offline score counts matching unique terms and scales by the square
  root of document vocabulary size.
- The fallback is approximate lexical semantics, not an LLM or an actual
  pretrained embedding result. Chroma vectors are used when the embedding
  model is available.

### Hybrid search and RRF

- `search(query, kind=None)` is the high-level pipeline: validate the query,
  select eligible chunks, score and fuse rankings, prioritize exact IDs,
  rerank candidates, then build result objects.
- `_rank()` sorts one score list; `_reciprocal_rank_fusion()` combines ranked
  lists with the existing smoothing constant of 60.
- `_exact_request_indices()` finds exact request-ID log chunks. The candidate
  builder places these first, removes duplicates, and caps the list at
  `candidate_count` (20 by default).
- `_rerank_candidates()` uses cross-encoder scores when available. Otherwise,
  it preserves the fallback ordering of exact-ID priority, RRF, BM25, then
  semantic score.
- `_build_results()` parses metadata and returns only `result_count` entries
  (three by default).

## 7. `log_rag/memory.py` — short- and long-term in-memory storage

- Memory is consulted only while answering user questions. Durable shared
  conversation history lives in SQLite; this module handles the in-memory
  context window and solution-note cache.
- Future annotations enables forward references in annotations.
- `deque` is used for efficient conversation-turn trimming.
- `dataclass` / `field` create the conversation state container.
- `Any` lets the simple key/value store hold strings or structured solution
  objects.
- `InMemoryStore` is a process-local dictionary wrapper; its docstring
  clarifies that it is not durable.
- `__init__` creates the dictionary.
- `put` stores/overwrites by key; `get` retrieves a value or supplied default.
- `values` returns a snapshot of stored values.
- `items` returns key/value pairs; the agent uses these to select prior
  solutions matching a request status.
- `LONG_TERM_MEMORY` is the shared process-level store for solution notes.
- On each app run, saved solution chunks in SQLite repopulate this cache.
- `ConversationMemory` is a dataclass with message deque, optional summary,
  and token thresholds.
- The app rebuilds its deque from the shared SQLite transcript at the start of
  each Streamlit run, so a new browser session can see prior turns.
- `token_estimate` approximates tokens by whitespace-separated words and
  ensures every message costs at least one.
- `add` appends a `{role, content}` message.
- `middleware_context()` keeps the overall sequence simple: summarize if
  needed, add the summary to context, trim to budget, and update the deque.
- `_should_summarize()` checks the token threshold and minimum message count.
- `_summarize_older_messages()` summarizes roughly half of older turns,
  keeping each turn's role and up to 16 words.
- `_limited_summary()` caps the summary at about one third of the token budget.
- `_trim_context()` removes oldest conversation turns until the context fits;
  if the remaining text is still too large, it truncates the first message as
  before.
- The stored deque excludes the synthetic system summary, while the returned
  prompt context includes it.

## 8. `log_rag/mcp_server.py` — MCP tools

- Future annotations enables modern type expressions.
- `Any` types request dictionaries.
- `FastMCP` constructs a lightweight MCP server.
- Database helpers connect MCP tools to the same configured SQLite file as
  Streamlit.
- `mcp = FastMCP(...)` names this server for MCP clients.
- `@mcp.tool()` registers `lookup_request` as an MCP-callable tool.
- `lookup_request` accepts an exact request ID.
- It initializes schema/seeds if needed, then returns one row or `None`.
- `lookup_requests_by_user` returns every request for an exact user ID.
- The next decorator registers `count_failed_requests`.
- That tool accepts an optional dataset and returns a structured dataset/count
  result from exact SQLite filtering.
- `main()` initializes the database and starts stdio transport for MCP.
- The `__name__ == "__main__"` guard starts the server only when this module
  is executed directly or with `python -m`.

## 9. `log_rag/mcp_client.py` — local MCP stdio client

- Future annotations enables modern annotations.
- `asyncio` runs the asynchronous MCP client calls from Streamlit's
  synchronous handler.
- `json` parses the MCP text result.
- `os` copies the parent environment for the MCP subprocess.
- `sys` selects the same Python executable that runs Streamlit.
- `Path` handles the DB path and project root.
- `Any` annotates decoded JSON results.
- MCP imports provide `ClientSession`, stdio server parameters, and the
  subprocess stream context.
- `get_db_path` uses the project's same configured DB path.
- `MCPDatabaseClient` owns the path and subprocess working directory.
- `__init__` resolves the path and determines the project root from this
  module's location.
- `lookup_request` invokes the async tool call with an ID and returns its
  decoded object.
- `lookup_requests_by_user` asks MCP for every row matching the exact user ID.
- `count_failed` invokes the count tool and converts the returned count to int.
- `_call` accepts tool name and JSON arguments.
- `StdioServerParameters` runs `python -m log_rag.mcp_server`, passes the
  database path in environment, and sets working directory to the project.
- The nested async context managers create subprocess pipes and initialize
  an MCP session.
- `session.call_tool` invokes the selected tool.
- An MCP-reported tool error is converted into `RuntimeError` with text
  details; it is not silently treated as success.
- No-content responses return `None`; literal JSON `null` also becomes
  Python `None`.
- Other text is decoded with `json.loads`.
- Invalid JSON raises a clear runtime error naming the MCP tool.

## 10. `tests/test_core.py` — what each test proves

### Test helpers

- `from __future__ import annotations` enables test type hints.
- `tempfile`, `unittest`, `Path`, and mock helpers build isolated databases
  and replace external collaborators.
- NumPy is used only to create fake embedding arrays.
- The project imports expose the database, agent, LLM adapter, memory, and
  retriever behavior under test.
- `FakeMCPClient` uses the temporary SQLite DB for exact lookups/counts and
  records which MCP-style operation the agent selected.
- `FakeEmbeddingModel` records the size of each encode request and returns
  fixed-shaped vectors for the vector-store tests.
- `FakeVectorStore` keeps embeddings keyed by chunk ID and provides a local
  stand-in for Chroma, verifying incremental sync and semantic query calls.
- `FakeResponseGenerator` records question/evidence/conversation inputs and
  returns deterministic answers. It avoids real OpenAI calls in agent tests.
- Its count branch answers from exact MCP count data.
- Its request branch uses the structured record and can reuse a matching
  prior solution as the recommendation.
- Its no-hit branch confirms missing requests are represented explicitly.

### Test fixture and individual tests

- `setUp` creates a temporary folder, gives each test its own SQLite file, and
  initializes 1,000 sample records.
- `tearDown` cleans up that temporary folder after each test.
- `test_seed_creates_one_structured_log_chunk_per_request` asserts exactly
  1,000 chunks, 1,000 unique request IDs, and the supplied request-2 comment.
- `test_solution_updates_database_and_adds_rag_chunk` saves a resolution,
  checks the `solution:2` chunk, and checks the requests table was updated.
- `test_conversation_history_persists_and_can_be_cleared` writes user and
  assistant turns, reloads them as a new session would, then clears the
  transcript.
- `test_retriever_refresh_only_encodes_new_or_changed_chunks` attaches the
  fake model and vector store, adds one solution, refreshes, and asserts only
  the new chunk is encoded and stored.
- `test_semantic_search_queries_persistent_vector_store` verifies semantic
  search asks the vector store for candidates and still prioritizes an exact
  request ID.
- `test_failed_count_is_exact_for_dataset` asserts request 2 is the only
  failed request in `rds_db.test1`.
- `test_exact_request_falls_back_to_mcp_when_rag_has_no_hit` starts with an
  empty retriever, asks for request 1, and verifies exact MCP fallback returns
  the complete status. It also checks the lookup path and the evidence passed
  to the fake generator.
- `test_hybrid_search_returns_exact_request_evidence` searches all mock chunks
  with model loading stubbed, confirms request 2 is top-ranked, and caps
  results at three.
- `test_agent_uses_mcp_for_exact_aggregate` asks for a failed count, checks
  the exact count in the answer, verifies MCP count was called, and confirms
  that exact count is part of the LLM evidence.
- `test_follow_up_uses_short_term_memory_for_request_id` asks a question with
  request 2, then asks “Why did it fail?” It checks both that request 2 is
  resolved again and that the previous user question reaches the generator.
- `test_failed_request_generates_and_indexes_recommendation` checks the
  failed log comment is present in generation evidence, verifies a
  recommendation is returned, and confirms its solution chunk was stored.
- `test_llm_receives_prior_solution_as_recommendation_context` creates a
  second failed request, saves a prior solution for request 2, queries
  request 4, and verifies the prior resolution is included for the model.
- `test_long_term_memory_solutions_are_included_in_llm_context` places a
  matching-status solution in `InMemoryStore`, queries a failed request, and
  asserts the memory note is included as prior-solution evidence.
- `test_openai_generator_requires_key_and_formats_api_call` first verifies a
  missing key raises an explicit error. Then it mocks the OpenAI SDK and
  checks JSON parsing, selected model, JSON response mode, and inclusion of
  retrieved evidence in the request. It does not call OpenAI.
- `test_memory_summarizes_and_trims_over_budget_context` adds long messages
  under a small token budget, checks an earlier-message summary was produced,
  and asserts the resulting context stays within the limit.
- The final `unittest.main()` guard supports running this file directly.

## 11. `requirements.txt` and `.gitignore`

### `log_rag/__init__.py`

- The module docstring labels `log_rag` as the request-log RAG Python package.
  It contains no runtime behavior; its presence makes the package explicit.

### `requirements.txt`

- `streamlit>=1.38,<2` allows supported Streamlit 1.x versions.
- `mcp>=1.9,<2` installs the MCP SDK while avoiding a future incompatible
  major version.
- `sentence-transformers>=3.0,<6` supplies local embedding and reranker
  model support.
- `chromadb>=0.5,<2` supplies the persistent local vector database.
- `openai>=1.40,<3` supplies OpenAI's supported Python client.
- `python-dotenv>=1.0,<2` loads local `.env` configuration.
- The bounds permit compatible updates but cap major versions that might
  change public APIs.

### `.gitignore`

- `.venv/` excludes the local Python virtual environment.
- `__pycache__/` and `*.py[cod]` exclude interpreter cache files.
- `data/*.db` excludes local SQLite databases.
- `data/vector_store/` excludes the local Chroma persistence files.
- `.env` excludes the private API key/config file from version control.

## 12. Configuration and run commands

1. Put your own API key in the root `.env` as `OPENAI_API_KEY=...`; the
   configured model is `OPENAI_MODEL=gpt-4o-mini`.
2. Install dependencies with `python -m pip install -r requirements.txt`.
3. Start the UI with `streamlit run app.py`.
4. Ask a request-specific question, for example `Why did request 2 fail?`.
5. The model recommendation is stored in SQLite/RAG and is available to
   question answering through retrieval and long-term memory.
6. Run validation with `python -m unittest discover -s tests -v`.

Because this project uses the OpenAI API, questions, relevant conversation
history, and retrieved log/solution data are sent to OpenAI when an answer is
generated. The API key itself is sent only as authentication by the OpenAI
client and is never placed into the prompt or printed by the application.
