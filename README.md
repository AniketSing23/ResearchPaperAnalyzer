
# ResearchPaperAnalyzer

ResearchPaperAnalyzer is a Python-based research paper analysis system that uses Retrieval-Augmented Generation (RAG), semantic search and a locally running Large Language Model (LLM) to extract meaningful insights from research papers in PDF format.

## Features

- Extracts text from research paper PDFs.
- Supports OCR for scanned PDF pages.
- Splits extracted text into smaller chunks.
- Generates semantic embeddings using BGE.
- Uses FAISS for efficient similarity search.
- Retrieves relevant research paper sections.
- Uses Ollama and Qwen3 to generate structured analysis.
- Exports results in JSON format.

## Architecture

PDF Input
   ↓
Text Extraction and OCR
   ↓
Text Chunking
   ↓
BGE Embeddings
   ↓
FAISS Vector Database
   ↓
Relevant Context Retrieval
   ↓
Ollama LLM (Qwen3)
   ↓
Structured JSON Output

## Technologies Used

- Python
- PyMuPDF
- Tesseract OCR
- Sentence Transformers
- BAAI/bge-small-en-v1.5
- FAISS
- Ollama
- Qwen3:4b
- NumPy

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/AniketSing23/ResearchPaperAnalyzer.git
cd ResearchPaperAnalyzer
```

### 2. Create virtual environment

```bash
python -m venv venv
```

### 3. Activate virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Install Ollama

Download Ollama from:

https://ollama.com/

Download the required model:

```bash
ollama pull qwen3:4b
```

Make sure Ollama is running.

## Usage

Run the analyzer:

```bash
python main.py "research_paper.pdf"
```

Specify an output filename:

```bash
python main.py "research_paper.pdf" --output "analysis.json"
```

## Analysis Output

The generated JSON contains:

- Title
- Research objective
- Problem statement
- Methodology
- Algorithms and technologies
- Dataset
- Key findings
- Contributions
- Limitations
- Future scope
- Conclusion

## Project Structure

```text
ResearchPaperAnalyzer/
│
├── main.py
├── pdf_extractor.py
├── chunker.py
├── vector_store.py
├── retriever.py
├── llm_caller.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Note

The system analyzes information retrieved from the PDF. Results may be incomplete if relevant information is not included in the retrieved excerpts. Always verify generated findings against the original research paper.
