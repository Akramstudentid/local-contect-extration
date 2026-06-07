# Local AI Contact Discovery System

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
playwright install chromium
```

### 2. Install Ollama + pull a model (for LLM mode)
```bash
# Install Ollama from https://ollama.com
ollama pull llama3       # recommended (~4.7GB)
# OR
ollama pull mistral      # lighter alternative (~4.1GB)
```

### 3. Run the app
```bash
streamlit run app.py
```

Browser opens at http://localhost:8501

---

## Features
- **Tab 1 – Discover:** Enter company domains → crawls with Playwright → extracts emails → classifies with Llama3/Mistral or rule-based engine → shows accuracy report → download CSV
- **Tab 2 – Validate CSV:** Upload any existing contact CSV → validates emails, industry match, department match → annotates each row with score + issues → download annotated CSV

## Accuracy
| Mode | Avg Accuracy | Speed |
|------|-------------|-------|
| Llama3 LLM | 75–90% | ~45s/domain |
| Mistral LLM | 70–85% | ~40s/domain |
| Rule-based | 60–75% | ~18s/domain |

Minimum threshold: **60%** (configurable in sidebar)

## Time Estimation
- LLM mode: ~45 seconds per domain
- Rule-based mode: ~18 seconds per domain
- Both crawl up to 10 pages per domain via Playwright

## File Structure
```
contact_discovery/
├── app.py              ← Streamlit UI (run this)
├── requirements.txt
├── README.md
├── core/
│   ├── crawler.py      ← Playwright web crawler
│   ├── classifier.py   ← Ollama LLM + rule-based classifier
│   └── validator.py    ← CSV validator & exporter
└── exports/            ← Auto-created, stores output CSVs
```