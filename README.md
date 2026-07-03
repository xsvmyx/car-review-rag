# CarReviewer RAG

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A **Retrieval-Augmented Generation (RAG)** system designed to query and summarize real-world car reviews. Built around a self-reflecting agentic workflow, it allows users to ask free-text questions about any car model and receive concise, factual summaries without hallucinations.

---

## Technical Features

- **Agentic Workflow with Reflection**: Utilizes `LangGraph` for a multi-step execution pipeline (`Retrieve` ➔ `Generate` ➔ `Reflect`). If the generated response fails strict quality control (e.g., hallucinated specs or missing user quotes), the system automatically critiques and regenerates the answer up to 3 times.
- **Smart Entity Extraction**: Analyzes user queries via Groq to identify distinct vehicle models, seamlessly handling comparisons and routing. 
- **Semantic Search**: Employs `SentenceTransformers` to generate embeddings and `Pinecone` for fast, threshold-based vector retrieval.
- **Fallback Handling**: Gracefully pivots queries unrelated to automobiles back to the main domain.
- **Strict Guardrails**: Prevents summarizing absent vehicles or making up reliability faults; responses are strictly bound to Pinecone context.

## Project Architecture

- `run.py`: The main command-line interface and entry point for chatting with the bot.
- `graphAgent.py`: Defines the LangGraph state machine (`AgentState`) and its nodes (`retrieve_node`, `generate_node`, `reflect_node`, `fallback_node`).
- `ragUtils/`: Core logic for RAG operations.
  - `extractVehicles.py`: Identifies car entities targeted by the user query.
  - `groqPrompt.py`: Prepares context and structures the inference prompts.
  - `groqCall.py`: Handles interactions with Groq models.
- `bot/`: Contains integrations for deployment platforms (Discord).

---

## Installation & Setup

1. **Clone the repository:**
```bash
git clone https://github.com/xsvmyx/car-review-rag.git
cd car-review-rag
```

2. **Create a virtual environment** (fish shell example):
```bash
python -m venv .venv
source .venv/bin/activate.fish
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Environment Variables:**
Create a `.env` file containing your required API credentials:
```env
PINECONE_API_KEY=your_pinecone_api_key
INDEX_v2=your_pinecone_index_name
GROQ_API_KEY=your_groq_api_key0
GROQ_API_KEY1=your_groq_api_key1
GROQ_API_KEY2=your_groq_api_key2
```

---

## Contributing Data

This tool relies directly on the scope of its vectorized data. If you have car reviews to share, contributions are welcome!

**Submission Guidelines:**
- Record the **Make, Model**, and **Year** (e.g., 2009 Nissan Xterra).
- Briefly mention the engine or trim if applicable.
- Provide the review text as exactly experienced.

**How to contribute:**
1. Submit your data via a **Pull Request** or open an **Issue**.
2. Once validated, your data will be vectorized and indexed into Pinecone, making the bot significantly smarter for those specific vehicles.