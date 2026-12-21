# ResearchPaperAnalyzer

A local PDF research paper analysis tool that uses section-aware text extraction, BGE embeddings, FAISS-based retrieval, and Ollama-powered structured JSON generation. The application runs locally on CPU and does not require a hosted API.

## Features

- **PDF Text Extraction:** Extracts text from research papers while accounting for document layout.
- **Section-Aware Chunking:** Organizes extracted text into meaningful sections and paragraphs.
- **Text Embeddings:** Generates semantic embeddings using `BAAI/bge-small-en-v1.5`.
- **Vector Search:** Uses FAISS for similarity-based information retrieval.
- **AI-Powered Analysis:** Uses a locally running Ollama model to analyze retrieved research-paper content.
- **Structured JSON Output:** Generates organized research-paper analysis in JSON format.
- **Optional OCR Support:** Uses Tesseract OCR to process scanned PDF pages when available.
- **Retrieval Debugging:** Saves retrieved contexts for inspection and troubleshooting.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Core programming language |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | BGE text embeddings |
| FAISS | Vector similarity search |
| Ollama | Local LLM inference |
| Qwen 2.5 (3B) | Research-paper analysis |
| Tesseract OCR | Optional scanned-page text extraction |
| NumPy | Numerical operations |

## Requirements

Before running the project, make sure you have:

- Windows 11
- Python 3.12
- Ollama installed and running locally
- Ollama model `qwen2.5:3b`
- Tesseract OCR installed and added to `PATH` (optional, for scanned pages)

## Installation and Setup

### 1. Clone the Repository

```powershell
git clone https://github.com/AniketSing23/ResearchPaperAnalyzer.git
cd ResearchPaperAnalyzer
```

### 2. Create a Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install and Configure Ollama

Download and install Ollama from [ollama.com/download](https://ollama.com/download).

On Windows, launch Ollama from the Start menu. Its local server normally runs in the background.

Download the required model:

```powershell
ollama pull qwen2.5:3b
```

The analyzer connects to Ollama through its local API:

```text
http://localhost:11434
```

### 5. Embedding Model

On the first run, the application downloads the following embedding model from Hugging Face:

```text
BAAI/bge-small-en-v1.5
```

An internet connection is required for the initial model download.

## Running the Project

To analyze a research paper, execute:

```powershell
python main.py "path\to\your-paper.pdf"
```

For example:

```powershell
python main.py "research_paper.pdf"
```

By default, the generated analysis is saved in the current working directory using the following naming format:

```text
<paper>_analysis.json
```

### Specify a Custom Output Path

You can also specify a custom output filename:

```powershell
python main.py "paper.pdf" --output "analysis.json"
```

## Output Structure

The application generates a structured JSON file containing four top-level objects:

- `document`
- `model`
- `analysis`
- `metadata`

The `analysis` object contains the following research-paper information:

| Field | Description |
|---|---|
| `title` | Title of the research paper |
| `research_objective` | Main objective of the research |
| `problem_statement` | Problem addressed by the paper |
| `methodology` | Research methodology and approach |
| `algorithms_and_technologies` | Algorithms and technologies discussed |
| `dataset` | Dataset information |
| `key_findings` | Important research findings |
| `contributions` | Main contributions of the research |
| `limitations` | Identified limitations |
| `future_scope` | Possible future research directions |
| `conclusion` | Overall conclusion of the paper |

Unsupported fields use the value `Not specified in the provided paper`.

## Project Pipeline

The system follows a Retrieval-Augmented Generation (RAG) workflow:

1. **PDF Extraction:** Extracts text from the input research paper and detects two-column layouts where possible.
2. **OCR Processing:** Uses Tesseract OCR for near-empty pages when available.
3. **Section Detection:** Groups paragraph blocks under detected section headings.
4. **Text Chunking:** Organizes extracted content into meaningful chunks.
5. **Embedding Generation:** Generates BGE embeddings for document passages.
6. **Vector Storage:** Stores and searches passage vectors using FAISS.
7. **Information Retrieval:** Retrieves relevant document contexts using category-specific queries and cosine similarity.
8. **LLM Processing:** Sends bounded retrieval contexts to the locally running Ollama model.
9. **JSON Generation:** Produces structured research-paper analysis and saves it as a JSON file.

Retrieval debug contexts are saved in the `retrieval_debug/` directory for inspection.

## Limitations

- PDF parsing and OCR may not perfectly recover unusual document layouts.
- Scanned pages and image-only tables may result in incomplete text extraction.
- Complex tables, figures and numerical results may require manual verification.
- The quality of generated analysis depends on the extracted text and retrieved context.
- The current pipeline analyzes individual research papers; multi-paper comparison and conversational question answering are not implemented.

## Future Improvements

Potential areas for further development include:

- Conversational question answering over research papers.
- Comparative analysis of multiple research papers.
- Improved extraction of tables, figures and mathematical expressions.
- Enhanced validation of extracted research findings.

## Author

**Aniket Singh**

GitHub: [AniketSing23](https://github.com/AniketSing23)
