# PolicyPulse.AI — Upgraded Prototype

PolicyPulse.AI is a smart insurance assistant for health and vehicle insurance. It combines:
- document intelligence
- RAG-based question answering
- policy explanation
- recommendation generation
- renewal reminders
- risk-aware guidance

## Model stack

- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Reranker**: `cross-encoder/ms-marco-MiniLM-L6-v2`
- **Extractive QA**: `deepset/roberta-base-squad2`
- **Zero-shot classifier**: `facebook/bart-large-mnli`
- **Generative LLM**: Groq `llama-3.1-8b-instant`

## Features

- Upload health or vehicle policy documents (`.md`, `.txt`, `.pdf`)
- Extract structured policy details:
  - policy type
  - premium
  - deductible
  - renewal date
  - coverage
  - exclusions
  - claim steps
- Build a vector store with chunked policy content
- Ask grounded questions over uploaded documents
- Generate plain-English policy explanations
- Produce personalized recommendations
- Show renewal reminders
- Surface risk-aware guidance

## Quick start

### Windows PowerShell

```powershell
cd C:\path\to\policypulse-ai-upgraded
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
notepad .env
python -m streamlit run app.py
```

### Mac/Linux

```bash
cd /path/to/policypulse-ai-upgraded
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
nano .env
python -m streamlit run app.py
```

## Configure `.env`

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_real_groq_api_key
GROQ_MODEL=llama-3.1-8b-instant
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L6-v2
QA_EXTRACTOR_MODEL=deepset/roberta-base-squad2
ZERO_SHOT_MODEL=facebook/bart-large-mnli
VECTOR_DB_DIR=data/vector_store
COLLECTION_NAME=policypulse_policies
RETRIEVAL_K=4
MAX_CHUNK_CHARS=900
CHUNK_OVERLAP=120
```

## How to use the app

1. Start the app.
2. Click **Load bundled sample policies** or upload your own insurance files.
3. Open **Document Intelligence** to extract policy details.
4. Ask questions in **RAG Q&A**.
5. Use **Policy Explanation**, **Recommendations**, and **Risk Guidance** tabs.
6. Review **Renewal Monitoring** cards.

## Suggested questions

- What is the deductible in my health policy?
- What exclusions are mentioned in the vehicle policy?
- When does this policy renew?
- Explain this collision coverage in simple language.
- What coverage gaps should I review?

## Project structure

```text
app.py
src/policypulse/
  config.py
  models.py
  utils.py
  ingestion.py
  retrieval/
    embeddings.py
    reranker.py
    vector_store.py
  extraction/
    qa_extractor.py
    zero_shot_classifier.py
  agents/
    document_intelligence.py
    rag_qa_agent.py
    explanation_agent.py
    recommendation_agent.py
    reminder_agent.py
    risk_guidance_agent.py
data/sample_policies/
tests/
```

## Notes

- The first run may take time because Hugging Face models download locally.
- If your machine is slow, the app still works in a lighter mode because extraction includes regex fallback logic.
- For classroom demos, load the bundled sample policies first.
