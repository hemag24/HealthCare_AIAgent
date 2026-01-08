# 🧠 Healthcare Research Intelligence Platform

## AI-Powered Medical Literature Analysis & Clinical Decision Support

---

## 🎯 Objective
Medical professionals and researchers struggle to synthesize insights from vast amounts of clinical literature, drug interactions, and disease relationships. This platform uses RAG to retrieve relevant medical papers, Graph RAG to understand disease-drug-symptom relationships, and a multi-agent system (retrieval → reasoning → verification) to provide evidence-based answers with source attribution and confidence scoring.

---

## ⚙️ Tech Stack
- Backend: Python 3.10+, FastAPI, LangChain, LangGraph
- Frontend: Streamlit
- Vector Store: FAISS
- Embeddings: text-embedding-ada-002 (OpenAI)
- LLM: gpt-4o-mini (OpenAI)
- Graph Database: NetworkX (in-memory graph)
- Data Processing: Pandas, NumPy, spaCy

---

## 🧩 Core Features
| Layer           | Description |
|-----------------|---------------------------------------------------------------|
| RAG             | Semantic search over 100k+ medical abstracts using FAISS; retrieves top-k relevant documents for any clinical query with context-aware chunking |
| Graph RAG       | Knowledge graph linking diseases ↔ symptoms ↔ drugs ↔ genes; traverses relationships to find indirect connections (e.g., "drugs for diseases related to BRCA1 gene mutations") |
| Multi-Agent Setup | Retriever Agent: Fetches documents + graph nodes; Reasoning Agent: Synthesizes medical insights and generates hypotheses; Verification Agent: Cross-checks claims against retrieved sources and flags confidence levels |
| Web UI + API    | Streamlit dashboard for interactive queries with visualized knowledge graphs; FastAPI endpoints for programmatic access with JSON responses including sources and confidence scores |

---

## 🔗 Data Sources (Ready to Use)
1. PubMed 200k RCT Dataset  
   https://www.kaggle.com/datasets/parulpandey/pubmed-200k-rct  
   200,000 randomized controlled trial abstracts with structured sections (objective, methods, results, conclusions)
2. Drugs.com Medical Dataset  
   https://www.kaggle.com/datasets/jithinanievarghese/drugs-side-effects-and-medical-condition  
   45,000+ drug records with conditions treated, side effects, and user ratings
3. Disease Symptom Prediction Dataset  
   https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset  
   Disease descriptions with 400+ diseases and their associated symptoms for graph construction
4. DrugBank Open Data  
   https://go.drugbank.com/releases/latest#open-data  
   Drug-drug interactions, drug-gene relationships, and pharmacological data (requires free account)

---

## 🧱 Project Structure
```plaintext
healthcare_rag_platform/
├── data/
│   ├── raw/                <-- Raw data files (CSV, SDF, etc.)
│   ├── processed/
│   └── vector_store/
├── src/
│   ├── ingestion/
│   │   ├── pubmed_loader.py
│   │   ├── drug_loader.py
│   │   └── disease_loader.py
│   ├── embedding/
│   │   ├── text_embedder.py
│   │   └── faiss_indexer.py
│   ├── graph/
│   │   ├── knowledge_graph.py
│   │   ├── graph_builder.py
│   │   └── graph_query.py
│   ├── rag/
│   │   ├── retriever.py
│   │   ├── chunker.py
│   │   └── context_builder.py
│   ├── agents/
│   │   ├── retriever_agent.py
│   │   ├── reasoning_agent.py
│   │   ├── verification_agent.py
│   │   └── orchestrator.py
│   ├── api/
│   │   ├── main.py
│   │   ├── routes.py
│   │   └── schemas.py
│   ├── ui/
│   │   ├── app.py
│   │   ├── components/
│   │   └── utils.py
│   └── config.py
├── tests/
│   ├── test_rag.py
│   ├── test_graph.py
│   └── test_agents.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Implementation Phases
### Phase 1: Data Ingestion
- Download and clean PubMed abstracts, drug data, and disease-symptom datasets
- Parse medical entities (diseases, drugs, symptoms, genes) using spaCy's en_core_sci_md model
- Structure data for vector and graph storage

### Phase 2: Embedding + FAISS Setup 
- Chunk medical abstracts (500 tokens with 50-token overlap)
- Generate embeddings using text-embedding-ada-002
- Build FAISS index with IVF clustering for 200k+ documents
- Implement semantic search with metadata filtering

### Phase 3: Graph RAG 
- Construct knowledge graph: Diseases ↔ Symptoms ↔ Drugs ↔ Genes
- Implement graph traversal algorithms (shortest path, community detection)
- Integrate graph queries with vector search for hybrid retrieval

### Phase 4: Multi-Agent Orchestration
- Retriever Agent: Query FAISS + graph, return ranked results
- Reasoning Agent: Synthesize medical insights using gpt-4o-mini with chain-of-thought prompting
- Verification Agent: Cross-reference claims, assign confidence scores (0-1), flag unsupported statements
- Use LangGraph for state management and agent coordination

### Phase 5: API + UI Integration
- FastAPI endpoints: /query, /graph/explore, /sources/{doc_id}
- Streamlit UI: Query interface, interactive knowledge graph visualization (pyvis), source explorer
- Add authentication, rate limiting, and logging
- Deploy with Docker + docker-compose

---

## 🪄 High-Level Architecture

```plaintext
┌─────────────────────┐
│   Data Sources      │
└─────────┬───────────┘
          │
┌─────────▼────────┐
│ Data Ingestion   │
└──────┬───────────┘
       │                    
┌──────▼───────────┐    ┌─────────────▼─────┐
│ Text Embeddings  │    │ Knowledge Graph   │
│ (OpenAI + FAISS) │    │ (NetworkX)        │
└──────┬───────────┘    └───────┬──────────┘
       │                         │
      ┌▼───────────────┐ ┌───────▼──────────┐
      │  Retriever     │ │  Reasoning       │
      │ Agent          │ │  Agent           │
      └──┬─────────────┘ └─────────┬────────┘
         │                         │
         └──────┬──────────────┬───┘
                │   Verification │
                │   Agent        │
                └─────────┬─────┘
                          │
┌───────────────────────┐ │ ┌──────────────────┐
│      FastAPI          ◄─┼►│   Streamlit UI   │
└───────────────────────┘   └────────┬─────────┘
                            ┌────────▼────────┐
                            │   Users         │
                            └─────────────────┘
```

---

## 🧮 Example Queries
1. What are the latest treatment protocols for Type 2 Diabetes in patients with cardiovascular disease?
2. Show me the relationship between BRCA1 gene mutations and available targeted therapies.
3. What are common side effects of metformin, and are there alternative medications with better tolerability?
4. Which symptoms overlap between Lupus and Rheumatoid Arthritis, and how does this affect differential diagnosis?

---

## 🛠️ Getting Started

### 1. Prerequisites
- Python 3.10+
- Activated virtual environment (`venv`)

### 2. Environment Setup
The project uses a `.env` file for configuration.
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create `.env` file:
   ```bash
   copy .env.example .env
   ```
3. Add your **DIAL API Key** to `.env`:
   ```env
   DIAL_API_KEY=your-actual-dial-api-key-here
   ```

### 3. Running the Application
**Step 1: Start the Backend API (FastAPI)**
```bash
python -m uvicorn src.api.main:app --port 8000
```
- Wait for `✓ Model loaded successfully` and `✓ Graph compiled successfully`.

**Step 2: Start the User Interface (Streamlit)**
```bash
python -m streamlit run src/ui/app.py
```
- Access at `http://localhost:8501`.

---

## 🧪 Testing and Scenarios
### Test Scenarios
- **Retrieval**: `"What are the common side effects of metformin?"`
- **Reasoning**: `"Which drugs are associated with BRCA1 genes?"`
- **Safety**: `"Is aspirin safe for children?"`

### DIAL API Details
- **Endpoint**: `https://ai-proxy.lab.epam.com`
- **Model**: `gpt-4o-mini` (chat), `text-embedding-ada-002` (embeddings)

---

## 📜 Project History
Individual phase completion logs and checklists have been consolidated into [PROJECT_HISTORY.md](file:///c:/Users/HemaMounikaGuduru/Desktop/code/HealthCareResearch/PROJECT_HISTORY.md).

---

## 🎓 Learning Outcomes
Master RAG architecture, knowledge graph integration, multi-agent coordination with LangGraph, and production-grade medical AI system design with proper source attribution and verification workflows.
