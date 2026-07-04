<div align="center">

# 🏛️ Sansad-v2
### AI Applications in Parliamentary Policy Analysis
**From Baseline RAG to Advanced Graph-RAG — A Two-Phase Implementation Framework**

*A domain-specialized, hallucination-resistant AI system for analyzing Indian Parliamentary proceedings.*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Neo4j](https://img.shields.io/badge/Neo4j-Knowledge%20Graph-008CC1?logo=neo4j&logoColor=white)](https://neo4j.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Search-4B8BBE)](https://www.trychroma.com/)
[![DuckDB](https://img.shields.io/badge/DuckDB-Relational%20KG-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![Pinecone](https://img.shields.io/badge/Pinecone-Vector%20DB-1C17FF)](https://www.pinecone.io/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20Inference-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![Mistral](https://img.shields.io/badge/Mistral--7B-Fine--Tuned-FF7000)](https://mistral.ai/)
[![LoRA](https://img.shields.io/badge/LoRA-PEFT%20Fine--Tuning-6E40C9)](https://arxiv.org/abs/2106.09685)
[![Cloudflare](https://img.shields.io/badge/Cloudflare-Workers%20AI-F38020?logo=cloudflare&logoColor=white)](https://developers.cloudflare.com/workers-ai/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## 📖 Overview

Indian Parliamentary records — spanning 18 Lok Sabhas and both Houses — hold enormous democratic and research value, but they're locked inside disconnected PDFs on portals like `sansad.in`, `eparlib.sansad.in`, and `rsdoc.nic.in`. There is no cross-session search, no way to trace how a ministry's position evolved, and no tooling for systematic accountability research.

**Sansad-v2** solves this by building a Retrieval-Augmented Generation (RAG) system purpose-built for legislative intelligence — one that is explicitly engineered to **never hallucinate** on government data.

The project was developed in two phases:

- **Phase 1 — Baseline RAG:** A production Streamlit application that scrapes, indexes, and analyzes parliamentary Q&A records using a multi-model LLM inference arena and an automated double-blind evaluation framework.
- **Phase 2 — Advanced Graph-RAG:** A dual-database architecture (`DuckDB` + `ChromaDB` + `Neo4j`) combined with a domain-specific, LoRA fine-tuned model — **`sansad-v2`** — that outperforms much larger generalist models on faithfulness and citation accuracy in this niche domain.

---

## ✨ Key Features

- 🔍 **Concurrent Dual-House Data Acquisition** — scrapes Lok Sabha (Solr-based `eparlib.sansad.in`) and Rajya Sabha (`rsdoc.nic.in`) records in parallel via `ThreadPoolExecutor`.
- 🧠 **Smart Keyword Expansion** — decomposes compound queries (e.g., *"Drone and/or UAV"*) into literal terms, acronym expansions, and domain-lexicon synonyms across a 47-mapping policy lexicon.
- 🕸️ **Hybrid Graph-RAG Retrieval** — fuses **DuckDB** (hard facts: dates, bills, ministries) with **ChromaDB** (soft semantic meaning) and **Neo4j** graph traversal (76,277 entities, ~40M relationships) for strict factual grounding.
- 🎯 **Anti-Hallucination Guardrails** — an "LLM-as-a-Judge" semantic filter intercepts vector-bleed, and a Graph-to-Text triplet translator ensures natural-language facts are never fabricated.
- 🧬 **Domain-Specific Fine-Tuning** — a two-stage LoRA pipeline transforms a base Mistral-7B into `sansad-v2`, specialized for parliamentary tone, terminology, and multi-turn debate.
- ⚖️ **Double-Blind Evaluation Framework** — an automated, anonymized 8-metric LLM-judge pipeline benchmarks models over 150 real-world questions, eliminating self-preference bias.
- ⚡ **Dual-Inference Routing** — deep conversational Q&A is served by the local fine-tuned model via **Ollama**, while heavy concurrent analytics are offloaded to **Cloudflare Workers AI** (Gemma 3 12B).
- 🌀 **Zero-Latency Predictive Caching** — a multi-threaded background worker pre-generates answers to likely follow-up questions.
- 📊 **Interactive Analytics Dashboard** — real-time Sentiment, Ministry Engagement, and Regional Focus visualizations built with Streamlit + Plotly.
- 🌐 **Secure Edge Deployment** — exposed publicly via a Cloudflare Tunnel without opening local ports or requiring cloud infrastructure.

---

## 🏗️ System Architecture

The diagram below reflects the live deployed architecture: a Streamlit frontend serving both local and public (Cloudflare Tunnel) users, backed by a Python retrieval pipeline that queries ChromaDB and Neo4j in parallel, routes analytics to Cloudflare Workers AI, and serves grounded conversational answers from a locally hosted, fine-tuned `sansad-v2` model via Ollama.

<div align="center">
<img src="assets/architecture-diagram.png" alt="Sansad-v2 System Architecture" width="100%">
</div>

**Request flow:**
1. A user (local or public, via Cloudflare Tunnel) submits a query through the **Streamlit Web UI**.
2. The **Python Backend Retrieval Pipeline** dispatches the query for both **semantic search** (ChromaDB) and **entity search** (Neo4j).
3. Neo4j returns raw graph triplets, which a **Graph-to-Text Translator** converts into natural-language facts.
4. Combined document context (vector + graph) is passed to the **local Ollama-hosted `sansad-v2` (7B)** model for grounded Q&A, and separately validated through an **LLM-as-a-Judge Anti-Hallucination Filter** before being routed to **Cloudflare Workers AI (Gemma 3 12B)** for fast concurrent dashboard analytics.
5. Both the deep conversational answer and the analytics response are streamed back to the Streamlit frontend.

---

## 🧩 Tech Stack

<table>
<tr><td><b>Languages</b></td><td>

`Python`

</td></tr>
<tr><td><b>Frontend / Dashboard</b></td><td>

`Streamlit` · `Plotly` · `Plotly Express` · `Graph Objects`

</td></tr>
<tr><td><b>LLM Inference & Serving</b></td><td>

`Ollama` (local) · `Cloudflare Workers AI` (Llama 4 Scout 17B, Gemma 3 12B, Mistral 7B, Granite 4.0 Micro) · `Llama 3.3 70B` (judge model)

</td></tr>
<tr><td><b>Fine-Tuning</b></td><td>

`LoRA` (Low-Rank Adaptation) · Base model: `Mistral-7B-Instruct-v0.2` · 4-bit `GGUF` quantization (`Q4_K_M`)

</td></tr>
<tr><td><b>Vector Search</b></td><td>

`ChromaDB` · `Pinecone` (Serverless, cosine similarity) · `all-MiniLM-L6-v2` sentence embeddings (384-dim)

</td></tr>
<tr><td><b>Knowledge Graph</b></td><td>

`Neo4j` (76,277 entities · ~40M relationships) · `DuckDB` (relational metadata store)

</td></tr>
<tr><td><b>Data Acquisition</b></td><td>

`concurrent.futures.ThreadPoolExecutor` · `PyMuPDF` / `fitz` · `pdfplumber` (fallback) · custom Solr / REST scrapers

</td></tr>
<tr><td><b>Evaluation</b></td><td>

Double-Blind LLM-as-a-Judge · RAG Triad (Faithfulness, Relevance, Formatting) · 8-Metric Rubric · Cosine Semantic Similarity · Cognitive Efficiency Metric

</td></tr>
<tr><td><b>Deployment</b></td><td>

`Cloudflare Tunnel` (secure public exposure) · Local GPU inference (edge-hardware optimized)

</td></tr>
</table>

---

## 🔬 The Two-Phase Framework

### Phase 1 — Baseline RAG Architecture
| Layer | Responsibility |
|---|---|
| **1. Data Acquisition** | Smart Keyword Parser → Concurrent Scraper (Lok Sabha + Rajya Sabha APIs) → PDF Downloader → Excel metadata export |
| **2. Intelligence & Inference** | PDF text extraction → semantic chunking (512 tokens, 50-token overlap) → `all-MiniLM-L6-v2` embedding → Pinecone indexing → Multi-Model Inference Arena (4 models × 4 task types) |
| **3. Automated Evaluation** | Double-Blind LLM Judge (Llama 3.3 70B) → RAG Triad grading → Semantic Similarity scoring → Cognitive Efficiency analytics → Streamlit dashboard |

Four analytical tasks were benchmarked across five policy domains (Child Labour, Damodar Valley Corporation, Digital India, NEP 2020, Women's Reservation Bill): **Executive Summarization**, **Policy Progression Timelines**, **Ministry Engagement Analysis**, and **Policy Gap Identification**.

> **Golden Quadrant finding:** Gemma 3 12B and Llama 4 Scout 17B delivered 99%+ quality at ~4s latency — outperforming a 70B model on the quality/latency trade-off for real-time workloads.

### Phase 2 — Advanced Graph-RAG + `sansad-v2`
The key insight: vector search alone can't capture rigid parliamentary metadata (who spoke, which ministry, what date). Phase 2 introduces a **dual-database Graph-RAG retriever**:

1. **Entity Extraction** — a lightweight local LLM (`llama3.2:1b`) extracts entities (names, ministries, bills) from the query.
2. **Graph Traversal** — Neo4j returns relationship facts (e.g., `Amit Shah -[BELONGS_TO]-> Ministry of Home Affairs`).
3. **Vector Search** — ChromaDB retrieves the top-3 semantically similar paragraphs.
4. **Context Assembly** — graph facts and vector paragraphs are concatenated with structural delimiters.
5. **Generation** — the fine-tuned `sansad-v2` model synthesizes an answer strictly from the assembled context.

---

## 🧬 Fine-Tuning Pipeline: Building `sansad-v2`

A **two-stage LoRA pipeline** transforms base Mistral-7B into a domain expert, without the cost of full-parameter training:


<div align="center">
<img src="assets/fine-tuning-pipeline.png" alt="Two-Stage LoRA Fine-Tuning Pipeline for Sansad-v2" width="80%">
</div>


**Why Mistral-7B as the base?** Its Sliding Window Attention (SWA) and Grouped-Query Attention (GQA) allow it to process the dense, long-context prompts generated by the Graph-RAG pipeline (graph triplets + vector paragraphs + chat history) within edge-hardware VRAM budgets. Its comparatively lower baseline domain expertise also acts as a "malleable slate" — forcing the model, post-fine-tuning, to rely on retrieved context rather than its own internal weights, which mitigates the *Knowledge Conflict* failure mode seen in models with higher parametric domain knowledge.

> **The actual research contribution isn't the base model — it's the Sequential Double Fine-Tuning strategy integrated with a Tri-Database (DuckDB + Neo4j + Chroma) RAG architecture.** Applying the same pipeline to a stronger base model would likely yield a marginally better `sansad-v3`; the pipeline itself is what's being validated here.

---

## 📊 Evaluation & Results

All results come from an automated **double-blind** pipeline: responses are stripped of model identity, graded blindly by a Cloudflare-hosted **Llama 3.3 70B** judge across **8 metrics**, over **150 real-world parliamentary questions** sourced from public discussion topics.

### Final Model Comparison (Averages across 150 questions)

| Model | Quality Score | Faithfulness | Citation Accuracy | Entity Grounding | FollowUp Quality | Domain Expertise |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`sansad-v2`** | **91.03** | **92.89** | **91.18** | **91.59** | **95.04** | 60.03 |
| `llama3.1:latest` | 88.41 | 90.64 | 89.98 | 89.83 | 94.69 | **62.71** |
| `mistral:latest` | 86.74 | 91.59 | 89.59 | 89.91 | 92.78 | 51.43 |
| `qwen2.5:latest` | 82.97 | 86.24 | 85.19 | 85.18 | 89.27 | 53.97 |

**Key takeaways:**
- `sansad-v2` leads on **Faithfulness**, **Citation Accuracy**, **Entity Grounding**, and **FollowUp Quality** — the metrics that matter most for high-stakes legislative research.
- The only metric where a generalist model wins is **Domain Expertise** (Llama 3.1's RLHF-driven formal tone), where accuracy is prioritized over surface style.
- Phase 1's five-model arena additionally identified **Gemma 3 12B** and **Llama 4 Scout 17B** as optimal for latency-sensitive, real-time interactive workloads (the "Golden Quadrant").

<details>
<summary><b>📐 Evaluation Metrics — Full Definitions</b></summary>

| Metric | Description |
|---|---|
| **Faithfulness** | Degree to which the answer is strictly derived from retrieved context (starts at 100, deducted per hallucinated claim) |
| **Citation Accuracy** | Precision in citing Constitutional Articles, Bills, Sessions, and Dates |
| **Entity Grounding** | Accuracy in linking entities (MPs, Ministries, Committees, Acts) to correct roles/relationships |
| **Relevance** | How directly the response addresses the prompt without tangential filler |
| **FollowUp Quality** | Ability to generate intelligent, critical counter-questions |
| **Domain Expertise** | Tone, formality, and structural match to professional parliamentary discourse |
| **Persuasiveness** | Strength of argument defense under critical follow-up |
| **Formatting** | Binary pass/fail for structural compliance (markdown, JSON, etc.) |

</details>

---

## 📁 Repository Structure

| Path | Contents |
|---|---|
| [`src/`](src/) | Core application code — scraper (`sansad_scraper.py`), vector index & knowledge graph builders (`build_vector_index.py`, `build_knowledge_graph.py`), Graph-RAG retriever (`graph_rag_retriever.py`), dataset generation (`generate_fqg_dataset.py`, `generate_unified_training_data.py`, `build_conversation_dataset.py`), and the Streamlit app (`streamlit_app.py`, `app.py`, `arena_tab.py`, `quality_eval_tab.py`) |
| [`eval/`](eval/) | Double-blind evaluation pipeline — `run_comparative_eval.py` (orchestrator) and `generate_visuals.py` (charts/plots) |
| [`models/`](models/) | Ollama `Modelfile`s for the base Mistral model and the fine-tuned `sansad-v2` |
| [`datasets used/`](datasets%20used/) | Fine-tuning and benchmark datasets — `conversation_dataset.jsonl`, `unified_master_dataset.jsonl`, `final_150_eval_topics.md` |
| [`comparison reports for sansad v2/`](comparison%20reports%20for%20sansad%20v2/) | Double-blind evaluation visualizations — quality distribution, radar chart, and advanced-metrics comparisons |
| [`model comparison reports/`](model%20comparison%20reports/) | Phase 1 per-domain benchmarking outputs, organized by keyword (NEP, Child Labour, Damodar, Digital India, Women's Reservation) |
| [`assets/`](assets/) | Architecture and fine-tuning diagrams used in this README |
| `metric_definitions.md` | Full definitions of the 8 double-blind evaluation metrics |
| `requirements.txt` | Python dependencies |

> Reflects the top-level layout of the repository; browse the folders above directly on GitHub for the current file-level contents, since these evolve as the project develops.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed locally (for `sansad-v2` inference)
- Neo4j instance (local or hosted)
- Pinecone / ChromaDB account or local instance
- Cloudflare account (Workers AI + Tunnel) — optional, for cloud analytics & public exposure

### Installation

```bash
git clone https://github.com/S-Chakraborty163/Application-of-AI-in-Parliamentary-sessions.git
cd Application-of-AI-in-Parliamentary-sessions

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the project root:

```env
PINECONE_API_KEY=your_pinecone_key
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
CLOUDFLARE_API_TOKEN=your_cloudflare_token
CLOUDFLARE_ACCOUNT_ID=your_account_id
```

### Running Locally

```bash
# 1. Pull and build the fine-tuned model in Ollama
ollama create sansad-v2 -f models/Modelfile-sansad-v2

# 2. Launch the Streamlit application
streamlit run src/streamlit_app.py
```

### Exposing Publicly (Cloudflare Tunnel)

```bash
cloudflared tunnel --url http://localhost:8501
```

> ⚠️ Update install/run commands above to match your actual scripts and dependency list before publishing.

---

## 🗺️ Roadmap

- [ ] **Multilingual Extension** — Hindi-medium parliamentary records via multilingual embeddings (LaBSE, multilingual-e5-large) and Hindi-capable LLMs (Airavata, Krutrim)
- [ ] **Agentic Multi-Turn Retrieval** — iterative evidence-gathering (ITER-RETGEN-style) to address corpus sparsity in low-density domains
- [ ] Expand the fine-tuning corpus beyond the current 1M+ example base
- [ ] `sansad-v3` — apply the sequential fine-tuning pipeline to a stronger base model

---

## ⚠️ Limitations

- **English-only** — a substantial share of ministerial responses are in Hindi/regional languages, currently unsupported.
- **Judge Bias** — the LLM judge may still exhibit verbosity or sycophancy bias; semantic similarity scoring partially, not fully, mitigates this.
- **Undocumented APIs** — `eparlib.sansad.in` and `rsdoc.nic.in` are unofficial, undocumented endpoints subject to breaking changes.

---


## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 📬 Contact

**Soumyajit Chakraborty**
📧 soumyajitc687@gmail.com · 💻 [GitHub](https://github.com/S-Chakraborty163) · 🔗 [LinkedIn](https://linkedin.com/in/soumyajit-chakraborty-111a742a1)

<div align="center">

*⭐ If you feel like contributing to the project or you have some interesting idea or any kind of useful update the project should include, then please drop an email.*

</div>
