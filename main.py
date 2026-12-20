
import argparse
import json
import time
from pathlib import Path

from pdf_extractor import extract_pages
from chunker import build_chunks
from vector_store import VectorStore

from retriever import (
    retrieve,
    retrieve_for_category,
    format_context
)

from llm_caller import get_client, call, MODEL


STRING_FIELDS = [
    "title",
    "research_objective",
    "problem_statement",
    "methodology",
    "dataset",
    "conclusion"
]

ARRAY_FIELDS = [
    "algorithms_and_technologies",
    "key_findings",
    "contributions",
    "limitations",
    "future_scope"
]

MISSING = "Not specified in the provided excerpts"


def validate_analysis(data):
    if not isinstance(data, dict):
        raise ValueError("The LLM response must be a JSON object.")

    validated = {}

    for field in STRING_FIELDS:
        value = data.get(field, MISSING)

        if not isinstance(value, str) or not value.strip():
            value = MISSING

        validated[field] = value.strip()

    for field in ARRAY_FIELDS:
        value = data.get(field, [MISSING])

        if not isinstance(value, list):
            value = [MISSING]

        value = [
            str(item).strip()
            for item in value
            if str(item).strip()
        ]

        validated[field] = value if value else [MISSING]

    return validated


def build_stage_contexts(vector_store):
    """
    Retrieve separate passages for each extraction stage.
    Preserve retrieval relevance instead of sorting all passages
    exclusively by page number.
    """

    stage_categories = {
        "title and research objectives": [
            "title_abstract",
            "objective",
            "problem"
        ],

        "methodology and architecture": [
            "methodology",
            "architecture",
            "algorithms"
        ],

        "datasets": [
            "pretraining_dataset",
            "evaluation_dataset"
        ],

        "experimental findings and contributions": [
            "experiments",
            "results",
            "contributions"
        ],

        "limitations, future scope and conclusion": [
            "limitations",
            "future_scope",
            "conclusion"
        ]
    }

    stage_contexts = {}

    for stage_name, categories in stage_categories.items():
        print(f"\nRetrieving passages for {stage_name}...")

        combined_chunks = []
        seen_ids = set()

        for category in categories:
            chunks = retrieve_for_category(
                vector_store,
                category
            )

            for chunk in chunks:
                if chunk.chunk_id not in seen_ids:
                    combined_chunks.append(chunk)
                    seen_ids.add(chunk.chunk_id)

        if not combined_chunks:
            raise ValueError(
                f"No chunks retrieved for stage: {stage_name}"
            )

        # Keep the retrieval ranking rather than reordering by page.
        stage_contexts[stage_name] = format_context(
            combined_chunks
        )

        print(
            f"Retrieved {len(combined_chunks)} unique chunks "
            f"for {stage_name}."
        )

        # Save retrieved passages for debugging and inspection.
        debug_dir = Path("retrieval_debug")
        debug_dir.mkdir(exist_ok=True)

        safe_name = (
            stage_name.lower()
            .replace(" ", "_")
            .replace(",", "")
        )

        debug_file = debug_dir / f"{safe_name}.txt"

        with debug_file.open("w", encoding="utf-8") as file:
            file.write(stage_contexts[stage_name])

        print(f"Saved retrieval context: {debug_file}")

    return stage_contexts


def analyze_pdf(pdf_path, output_path):
    start_time = time.time()

    print("\n1. Extracting PDF content...")

    blocks = extract_pages(pdf_path)

    if not blocks:
        raise ValueError(
            "No text could be extracted from the PDF. "
            "Check whether it is valid or scanned."
        )

    pages_processed = len({
        block.page_num for block in blocks
    })

    print(f"Extracted content from {pages_processed} pages.")

    print("\n2. Creating text chunks...")

    chunks = build_chunks(blocks)

    if not chunks:
        raise ValueError("No text chunks were created.")

    print(f"Created {len(chunks)} chunks.")

    print("\n3. Generating embeddings and building FAISS index...")

    vector_store = VectorStore()
    vector_store.build(chunks)

    print("\n4. Retrieving relevant research sections...")

    retrieved_chunks = retrieve(vector_store)

    if not retrieved_chunks:
        raise ValueError("No relevant chunks were retrieved.")

    print("\nCreating separate contexts for extraction stages...")

    stage_contexts = build_stage_contexts(vector_store)

    for stage_name, context in stage_contexts.items():
        if not context.strip():
            raise ValueError(
                f"Retrieved context is empty for {stage_name}."
            )

    total_context_words = sum(
        len(context.split())
        for context in stage_contexts.values()
    )

    print(
        f"\nTotal words across stage contexts: "
        f"{total_context_words}"
    )

    print("\n5. Connecting to Ollama...")

    client = get_client()

    print("\n6. Generating research paper analysis...")

    response = call(client, stage_contexts)

    try:
        analysis_data = json.loads(response)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"The LLM returned invalid JSON: {error}"
        ) from error

    analysis = validate_analysis(analysis_data)

    elapsed_time = round(time.time() - start_time, 2)

    output = {
        "document": Path(pdf_path).name,
        "model": MODEL,
        "analysis": analysis,
        "metadata": {
            "pages_processed": pages_processed,
            "chunks_created": len(chunks),
            "chunks_retrieved": len(retrieved_chunks),
            "stage_contexts_created": len(stage_contexts),
            "tokens_sent_estimate": total_context_words,
            "time_seconds": elapsed_time
        }
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nAnalysis completed successfully!")
    print(f"Time taken: {elapsed_time} seconds")
    print(f"Output saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "ResearchPaperAnalyzer - Research Paper Analysis using RAG"
        )
    )

    parser.add_argument(
        "pdf",
        help="Path to the research paper PDF"
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON file path"
    )

    args = parser.parse_args()

    pdf_path = Path(args.pdf)

    if not pdf_path.is_file():
        parser.error(f"PDF file not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        parser.error("Please provide a PDF file.")

    output_path = args.output or (
        pdf_path.stem + "_analysis.json"
    )

    try:
        analyze_pdf(pdf_path, output_path)

    except KeyboardInterrupt:
        print("\nAnalysis interrupted by user.")

    except Exception as error:
        print(f"\nERROR: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
