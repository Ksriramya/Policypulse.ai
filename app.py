from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st

from policypulse.config import ModelRegistry, Settings
from policypulse.ingestion import PolicyIngestor
from policypulse.agents.document_intelligence import DocumentIntelligenceAgent
from policypulse.agents.explanation_agent import ExplanationAgent
from policypulse.agents.recommendation_agent import RecommendationAgent
from policypulse.agents.reminder_agent import ReminderAgent
from policypulse.agents.risk_guidance_agent import RiskGuidanceAgent
from policypulse.agents.rag_qa_agent import RAGQAAgent
from policypulse.retrieval.vector_store import VectorStoreService


st.set_page_config(page_title="PolicyPulse.AI", layout="wide")


@st.cache_resource
def get_services():
    settings = Settings()
    registry = ModelRegistry(settings)
    vector_store = VectorStoreService(settings, registry)
    return {
        "settings": settings,
        "registry": registry,
        "vector_store": vector_store,
        "ingestor": PolicyIngestor(settings.max_chunk_chars, settings.chunk_overlap),
        "doc_agent": DocumentIntelligenceAgent(registry),
        "qa_agent": RAGQAAgent(settings, registry, vector_store),
        "explainer": ExplanationAgent(registry),
        "recommender": RecommendationAgent(registry),
        "reminder": ReminderAgent(),
        "risk": RiskGuidanceAgent(registry),
    }


def init_state():
    st.session_state.setdefault("loaded_files", [])
    st.session_state.setdefault("structured_policies", {})
    st.session_state.setdefault("selected_doc", None)


def main():
    init_state()
    services = get_services()
    vector_store = services["vector_store"]

    st.title("PolicyPulse.AI")
    st.caption("Smart insurance assistant for health and vehicle policies using document intelligence, RAG, and specialized AI agents.")

    left, right = st.columns([1, 2])

    with left:
        st.subheader("Policy Ingestion")

        if st.button("Load bundled sample policies", use_container_width=True):
            results = vector_store.ingest_directory("data/sample_policies")
            for item in results:
                if item.get("duplicate"):
                    st.info(f"{item['filename']}: {item['message']}")
                else:
                    st.success(f"{item['filename']}: {item['message']}")

        uploads = st.file_uploader(
            "Upload policy files",
            type=["md", "txt", "pdf"],
            accept_multiple_files=True,
        )

        if uploads and st.button("Ingest uploaded files", use_container_width=True):
            upload_dir = ROOT / "data" / "uploaded"
            upload_dir.mkdir(parents=True, exist_ok=True)
            for uploaded in uploads:
                target = upload_dir / uploaded.name
                target.write_bytes(uploaded.read())
                result = vector_store.ingest_path(target)
                if result.get("duplicate"):
                    st.info(f"{result['filename']}: {result['message']}")
                else:
                    st.success(f"{result['filename']}: {result['message']}")

        docs = vector_store.list_documents()
        st.markdown("### Documents in store")
        for doc in docs:
            st.write(f"- {doc}")

        if docs:
            selected = st.selectbox("Select document", docs, index=0)
            st.session_state["selected_doc"] = selected

    with right:
        tabs = st.tabs([
            "Document Intelligence",
            "RAG Q&A",
            "Policy Explanation",
            "Recommendations",
            "Renewal Monitoring",
            "Risk Guidance",
            "Document Viewer",
        ])

        selected_doc = st.session_state.get("selected_doc")

        if selected_doc:
            chunks = vector_store.get_document_chunks(selected_doc)
            full_text = "\n\n".join(c["text"] for c in chunks)
            policy_type = chunks[0]["metadata"].get("policy_type", "unknown") if chunks else "unknown"
        else:
            chunks = []
            full_text = ""
            policy_type = "unknown"

        with tabs[0]:
            st.subheader("Structured Policy Extraction")
            if not selected_doc:
                st.info("Load or upload a policy first.")
            else:
                if st.button("Analyze selected policy", use_container_width=True):
                    structured = services["doc_agent"].analyze(selected_doc, policy_type, full_text)
                    st.session_state["structured_policies"][selected_doc] = structured
                structured = st.session_state["structured_policies"].get(selected_doc)
                if structured:
                    st.json({
                        "filename": structured.filename,
                        "policy_type": structured.policy_type,
                        "premium_amount": structured.premium_amount,
                        "deductible": structured.deductible,
                        "renewal_date": structured.renewal_date,
                        "coverage_items": structured.coverage_items,
                        "exclusions": structured.exclusions,
                        "claim_terms": structured.claim_terms,
                        "labels": structured.labels,
                        "summary": structured.summary,
                    })

        with tabs[1]:
            st.subheader("RAG-based Policy Question Answering")
            question = st.text_input("Ask about your uploaded policy")
            if st.button("Get grounded answer", use_container_width=True):
                if not question.strip():
                    st.warning("Enter a question first.")
                else:
                    result = services["qa_agent"].answer(question)
                    st.markdown("#### Answer")
                    st.write(result["answer"])
                    if result["sources"]:
                        st.markdown("#### Sources")
                        for src in result["sources"]:
                            st.write(f"- {src}")

        with tabs[2]:
            st.subheader("Plain-English Policy Explanation")
            clause = st.text_area("Paste a clause or use text from the selected document", value=chunks[0]["text"][:1200] if chunks else "")
            if st.button("Explain clause", use_container_width=True):
                if clause.strip():
                    st.write(services["explainer"].explain(clause))
                else:
                    st.warning("Paste a clause first.")

        with tabs[3]:
            st.subheader("Personalized Recommendations")
            structured = st.session_state["structured_policies"].get(selected_doc)
            if structured and st.button("Generate recommendations", use_container_width=True):
                st.write(services["recommender"].recommend(structured))
            elif not structured:
                st.info("Run document intelligence first for the selected policy.")

        with tabs[4]:
            st.subheader("Insurance Monitoring and Renewal Reminders")
            structured = st.session_state["structured_policies"].get(selected_doc)
            if structured:
                reminders = services["reminder"].build_reminders(structured.renewal_date)
                for r in reminders:
                    st.info(r)
            else:
                st.info("Run document intelligence first for the selected policy.")

        with tabs[5]:
            st.subheader("Risk-aware Guidance")
            structured = st.session_state["structured_policies"].get(selected_doc)
            if structured and st.button("Generate risk guidance", use_container_width=True):
                st.write(services["risk"].guide(structured))
            elif not structured:
                st.info("Run document intelligence first for the selected policy.")

        with tabs[6]:
            st.subheader("Document Viewer")
            if not selected_doc:
                st.info("Load a document first.")
            else:
                st.write(f"Viewing: {selected_doc}")
                for idx, chunk in enumerate(chunks, start=1):
                    with st.expander(f"Chunk {idx}"):
                        st.write(chunk["text"])
                        st.caption(str(chunk["metadata"]))


if __name__ == "__main__":
    main()
