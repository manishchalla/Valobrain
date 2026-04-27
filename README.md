# 🎮 ValoBrain — Valorant AI Coach

An AI-powered, memory-persistent coaching system built on real Riot Games match data.
Fine-tunes Mistral-7B with QLoRA/Unsloth, uses LangGraph for agent orchestration, and
mem0 for cross-session player memory.

---

## 🏗 Architecture

```
Riot Games API (live match data)
        ↓
  Data Pipeline (fetch + parse matches)
        ↓
  Qdrant Vector DB (player performance embeddings)
        ↓
  LangGraph Agent ←→ mem0 (persistent player memory)
        ↓
  Fine-tuned Mistral-7B (QLoRA via Unsloth)
        ↓
  Streamlit Dashboard (coaching UI)
```

---

## 🚀 Quick Start (Windows / Mac / Linux)

### Step 1 — Prerequisites

- Python 3.10 or 3.11 (recommended)
- Git
- 8GB+ RAM (16GB recommended for fine-tuning)
- GPU optional — CPU mode works for inference

### Step 2 — Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/valobrain.git
cd valobrain
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Step 3 — Get your free Riot API key

1. Go to https://developer.riotgames.com/
2. Log in with your Riot account (free)
3. Click "Generate API Key" — it's instant and auto-approved
4. Key expires every 24 hours on dev tier (regenerate daily, or apply for production key)

### Step 4 — Configure environment

```bash
cp .env.example .env
# Edit .env and add your keys (see below)
```

### Step 5 — Start Qdrant (vector database) via Docker

```bash
docker run -d -p 6333:6333 qdrant/qdrant
```

> No Docker? Use the in-memory Qdrant mode by setting `QDRANT_IN_MEMORY=true` in .env

### Step 6 — Run the app

```bash
# Option A: Full Streamlit UI
streamlit run src/ui/dashboard.py

# Option B: CLI coach
python src/cli_coach.py --player "YourRiotID#TAG"

# Option C: Just fetch and analyze matches
python scripts/fetch_matches.py --player "YourRiotID#TAG" --count 20
```

---

## 🔑 Environment Variables (.env)

```
RIOT_API_KEY=RGAPI-your-key-here
HENRIK_API_KEY=your-henrik-key        # optional, free at henrikdev.xyz
OPENAI_API_KEY=sk-...                 # optional, for GPT-4 fallback
OLLAMA_BASE_URL=http://localhost:11434 # if using local Ollama
QDRANT_URL=http://localhost:6333
QDRANT_IN_MEMORY=false
MEM0_STORAGE_PATH=./data/memory
LOG_LEVEL=INFO
```

---

## 🎯 Features

| Feature | Description |
|---|---|
| **Live Match Fetch** | Pull real match history from Riot API |
| **Performance Analysis** | KDA, HS%, damage delta, clutch rate, agent stats |
| **AI Coaching** | Personalized tips from fine-tuned Mistral-7B |
| **Memory** | Agent remembers your weaknesses across sessions |
| **Multi-agent** | Specialist agents for aim, strategy, agent-pick |
| **Dashboard** | Streamlit UI with charts + chat interface |

---

## 🤖 LLM Backend — pick one

| Option | Cost | Speed | Setup |
|---|---|---|---|
| **Groq** ✅ (default) | **Free** | Very fast | Get key at [console.groq.com/keys](https://console.groq.com/keys) |
| **Ollama** | Free | Moderate | `ollama pull mistral` (no internet after pull) |
| **OpenAI** | ~$0.01/session | Fast | Add `OPENAI_API_KEY` to `.env` |
| **Fine-tuned** | Free (GPU only) | Fast | Run `scripts/finetune.py` |

### Groq free models (set `GROQ_MODEL` in `.env`)
| Model | Speed | Quality |
|---|---|---|
| `llama-3.1-8b-instant` | ⚡ Fastest | Good |
| `llama-3.3-70b-versatile` | Fast | Best free |
| `mixtral-8x7b-32768` | Fast | Great balance |
| `gemma2-9b-it` | Fast | Good |

---

## 📁 Project Structure

```
valobrain/
├── src/
│   ├── agents/
│   │   ├── coach_agent.py       # LangGraph orchestrator
│   │   ├── aim_analyst.py       # Headshot & accuracy specialist
│   │   ├── strategy_analyst.py  # Positioning & rotation specialist
│   │   └── agent_picker.py      # Agent/meta recommendation
│   ├── api/
│   │   ├── riot_client.py       # Riot Games API wrapper
│   │   └── henrik_client.py     # Henrik unofficial API wrapper
│   ├── memory/
│   │   └── player_memory.py     # mem0 persistent memory layer
│   ├── rag/
│   │   ├── embedder.py          # Text → vector embeddings
│   │   └── retriever.py         # Qdrant semantic retrieval
│   ├── ui/
│   │   └── dashboard.py         # Streamlit frontend
│   └── utils/
│       ├── match_parser.py      # Parse raw Riot API responses
│       └── stats_calculator.py  # Compute derived performance metrics
├── scripts/
│   ├── fetch_matches.py         # CLI: pull match history
│   ├── generate_training_data.py # Build QLoRA dataset
│   └── finetune.py              # QLoRA training with Unsloth
├── configs/
│   └── agent_config.yaml        # Agent prompts + parameters
├── tests/
├── notebooks/
│   └── exploration.ipynb        # EDA on match data
├── .env.example
├── requirements.txt
└── README.md
```

---

## 🧪 Testing

```bash
pytest tests/ -v
```

---

## 💡 Interview Talking Points

- **QLoRA**: 4-bit quantized LoRA — trains Mistral-7B in ~12GB VRAM vs 80GB for full fine-tune
- **Unsloth**: 2–5x faster training via custom CUDA kernels, 70% less memory
- **LangGraph**: Stateful multi-agent graph — each node is an agent, edges are conditional logic
- **mem0**: Stores player weaknesses as embeddings; retrieves them each session for continuity
- **Qdrant**: Vector DB for semantic similarity search on match performance patterns
- **vLLM**: Production inference — 3–4x faster than HuggingFace generate() via PagedAttention

---

## 📜 License

MIT — free to use, modify, and showcase in interviews.
