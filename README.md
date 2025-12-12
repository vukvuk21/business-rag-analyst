# Business RAG Analyst

Business RAG Analyst is a conversational analytics system that answers user questions by dynamically routing them to the correct data source.

The system supports:
- a **SQL Agent** for structured business data stored in a relational database
- a **Retrieval-Augmented Generation (RAG)** pipeline for unstructured documents such as business reports and PDFs

The core design goal is **reliability and interpretability**, achieved through explicit routing and validation layers rather than a single monolithic agent.
## System Architecture

The system is composed of three main components:

1. **Router**
   - Classifies each user question
   - Decides whether the answer should be produced using SQL or RAG
   - Routing is based on *where the answer lives*, not on question wording

2. **SQL Agent**
   - Uses an LLM-powered SQL agent to query a relational database
   - Handles filtering, aggregation, grouping, and numeric comparisons
   - Designed for deterministic, structured answers

3. **RAG Pipeline**
   - Answers questions using unstructured documents
   - Implements retrieval, reranking, and answer grounding
## Routing Strategy

Instead of using a single agent for all tasks, the system uses an explicit router.

Reasoning:
- SQL and RAG have fundamentally different failure modes
- Routing is a *source-of-truth decision*, not a linguistic decision
- Deterministic routing improves stability, debuggability, and trust

The router:
- uses deterministic rules for high-confidence structured queries
- falls back to an LLM-based classifier only for ambiguous cases
## SQL Agent

The SQL Agent is responsible for answering questions whose answers can be obtained from structured tables.

The database schema includes fields such as:
- company name
- sector and industry
- revenue (2023, 2024)
- number of employees
- market capitalization
- founding year

Typical SQL questions include:
- counting records
- filtering by attributes
- numeric comparisons
- aggregations and rankings
## RAG Pipeline

The RAG pipeline is implemented with multiple quality-improving stages:

### 1. Document Processing
- PDF loading and text extraction
- Chunking into manageable text segments

### 2. Query Transformation
- User questions are transformed into 1–3 focused search queries
- Improves recall and retrieval accuracy for complex questions

### 3. Vector Retrieval
- Embeddings are generated for document chunks
- FAISS is used as the vector index
- Top-k candidate chunks are retrieved

### 4. LLM-Based Reranking
- Retrieved chunks are reranked using an LLM
- Each chunk is scored (0–10) based on semantic relevance

### 5. Answer Generation
- The answer is generated using only the reranked context

### 6. Sentence-Level Validation
- Each sentence in the generated answer is validated against the retrieved context
- Unsupported sentences are removed
- The final answer contains only grounded information, with source attribution

## Use of LangChain

LangChain is used selectively in this project as an orchestration and abstraction layer,
not as a black-box solution.

Specifically, LangChain is used for:
- building an LLM-powered SQL Agent
- constructing a modular RAG chain
- managing prompts and tool interfaces


## How to Run

1. Install dependencies:
```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key
python src/run.py
