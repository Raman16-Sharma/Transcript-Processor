# Transcript Processor

A hands-on RAG workshop project that processes raw meeting transcripts into searchable, contextual chunks using LangChain.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.13 |
| UI | Streamlit |
| Text Splitting | LangChain — `RecursiveCharacterTextSplitter` |
| Charts | Altair |
| LLM API | OpenRouter (via OpenAI SDK) |
| Data Validation | Pydantic v2 |
| Output Format | JSON |

---

## Getting Started

### Step 1 — Clone the repo

```bash
git clone https://github.com/Raman16-Sharma/Transcript-Processor.git
cd Transcript-Processor
```

### Step 2 — Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
# Windows: venv\Scripts\activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Add your API key

```bash
cp .env.example .env
```

Open the `.env` file and replace the placeholder with your actual key:

```
OPENROUTER_API_KEY=your-openrouter-api-key-here
DEFAULT_MODEL=meta-llama/llama-3.1-8b-instruct:free
```

> Get a free API key at [openrouter.ai](https://openrouter.ai).  
> The default model `meta-llama/llama-3.1-8b-instruct:free` is free to use with no credits needed.

### Step 5 — Run the app

```bash
streamlit run streamlit_app.py
```

Open **http://localhost:8501** in your browser.

---

## How to Use the App

1. **Upload a transcript** — use the sidebar to upload any `.txt` file, or leave it blank to use the default `meeting_01.txt`
2. **Set chunking parameters** — default is 800-char chunks with 100-char overlap (as per DIY 1)
3. **Set metadata** — `source` auto-fills from the filename, `type` defaults to `transcript`
4. **Click ▶ Run Processor** — chunks are generated and saved to `processed_transcript.json`
5. **Explore** — browse individual chunks, view the size distribution chart, and download the JSON

---

## Run Modules via CLI

```bash
# Module 1 — Test your OpenRouter API connection
python3 module1_llm_basics/api_setup.py

# Module 2 — Prompt engineering & structured outputs
python3 module2_prompt_engineering/structured_outputs.py

# Module 3 — Transcript chunker (CLI version of DIY 1)
python3 module3_langchain/transcript_processor.py
```

---

## Project Structure

```
Transcript-Processor/
├── data/
│   └── meeting_01.txt                   # Sample 12-page meeting transcript
├── module1_llm_basics/
│   └── api_setup.py                     # OpenRouter connection & basic completions
├── module2_prompt_engineering/
│   └── structured_outputs.py            # Few-shot, chain-of-thought, Pydantic JSON
├── module3_langchain/
│   ├── transcript_processor.py          # CLI version of DIY 1
│   └── processed_transcript.json        # Generated output
├── streamlit_app.py                     # Interactive Streamlit UI
├── requirements.txt                     # Python dependencies
├── .env.example                         # Copy this to .env and add your API key
└── .gitignore
```

---

## What DIY 1 Does

| Step | Action |
|---|---|
| 1 | Load raw `.txt` transcript |
| 2 | Split using `RecursiveCharacterTextSplitter` (800 chars / 100 overlap) |
| 3 | Attach `{"source": "meeting_01", "type": "transcript"}` to every chunk |
| 4 | Export all chunks to `processed_transcript.json` |
