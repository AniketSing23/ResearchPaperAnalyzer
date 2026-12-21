# ResearchPaperAnalyzer

Local PDF research paper analysis with section-aware text extraction, BGE embeddings, FAISS retrieval and Ollama JSON generation. It runs on CPU and does not use a hosted API.

## Requirements

- Windows 11 and Python 3.12
- Ollama installed and running locally with `qwen2.5:3b` available
- Tesseract OCR installed and on `PATH` for scanned pages (optional)

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
ollama pull qwen2.5:3b
```

The first run downloads `BAAI/bge-small-en-v1.5` from Hugging Face. Install Ollama from [ollama.com/download](https://ollama.com/download). On Windows, launch Ollama from the Start menu; its local server normally runs in the background. Then run `ollama pull qwen2.5:3b` in PowerShell. The analyzer checks Ollama's local API at `http://localhost:11434` and reports an error if it cannot connect.

## Run

```powershell
python main.py "path\to\your-paper.pdf"
```

By default, output is written in the current working directory as `<paper>_analysis.json`. Choose another path with:

```powershell
python main.py "paper.pdf" --output "analysis.json"
```

The output has a `document`, `model`, `analysis` and `metadata` object. `analysis` contains title, objective, problem, methodology, algorithms and technologies, datasets, findings, contributions, limitations, future scope and conclusion. Unsupported fields use `Not specified in the provided paper`.

## Pipeline notes

PDF text is read in column order where a two-column layout is detected; near-empty pages use Tesseract when available. Paragraph blocks are grouped under detected headings and reference/acknowledgement sections are excluded. BGE passage vectors are generated once, category queries are embedded as a batch, and cosine similarity is searched through FAISS. Retrieval contexts are bounded before the local LLM call. Debug retrieval contexts are written to `retrieval_debug/` for inspection.

The PDF parser and OCR cannot perfectly recover every unusual layout or image-only table. Check extracted numerical results against the paper when the source has complex tables or scans.
