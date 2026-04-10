# PolicyPulse.AI Architecture

## End-to-end flow

```text
User Uploads Policy File
        |
        v
Document Loader (.md/.txt/.pdf)
        |
        v
Chunking + Metadata Attachment
        |
        +--------------------------+
        |                          |
        v                          v
Document Intelligence        Embedding Pipeline
(BERT QA + zero-shot)        all-MiniLM-L6-v2
        |                          |
        v                          v
Structured Policy JSON       ChromaDB Vector Store
        |                          |
        +------------+-------------+
                     |
                     v
               RAG Retrieval
         retrieve -> rerank -> select
                     |
                     v
              Agent Orchestrator
   +-----------+-----------+------------+-----------+
   |           |           |            |           |
   v           v           v            v           v
Explain     Recommend   Remind      Risk Guide   Q&A
                     |
                     v
                Streamlit UI
```
