
import argparse
import json
import re
import time
from pathlib import Path

from pdf_extractor import extract_pages
from chunker import build_chunks
from vector_store import VectorStore

from retriever import (
    retrieve_all_categories,
    select_chunks,
    format_context,
    select_stage_chunks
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

MISSING = "Not specified in the provided paper"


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


def build_stage_contexts(vector_store, all_results):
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
            "algorithms",
            "pretraining_dataset"
        ],

        "pretraining datasets": ["pretraining_dataset"],
        "evaluation datasets": ["evaluation_dataset"],

        "experimental findings": [
            "experiments",
            "results"
        ],

        "contributions": ["contributions", "methodology", "objective"],

        "limitations, future scope and conclusion": [
            "limitations",
            "future_scope",
            "conclusion"
        ]
    }

    stage_contexts = {}

    for stage_name, categories in stage_categories.items():
        print(f"\nRetrieving passages for {stage_name}...")

        combined_chunks = select_stage_chunks(
            categories,
            all_results,
            per_category=10 if "datasets" in stage_name or "methodology" in stage_name else 6
        )

        if stage_name == "title and research objectives":
            abstract_chunks = [
                chunk for chunk in vector_store.chunks
                if chunk.page_start <= 1 <= chunk.page_end
                and "abstract" in chunk.text.lower()
            ]
            abstract_ids = {chunk.chunk_id for chunk in abstract_chunks}
            combined_chunks = abstract_chunks + [
                chunk for chunk in combined_chunks
                if chunk.chunk_id not in abstract_ids
            ]
        elif stage_name in {"pretraining datasets", "evaluation datasets"}:
            if stage_name == "pretraining datasets":
                usage_pattern = r"pretrain(?:ed|ing)?|pre-training|training corpus|training dataset|we (?:collected|compiled|assembled|used)|trained on|data were collected"
            else:
                usage_pattern = r"evaluat(?:e|ed|ion)|test(?:ed|ing)?|validat(?:e|ed|ion)|fine[ -]?tun(?:e|ed|ing)|we (?:used|evaluated|tested|applied)|data were used|samples?"
            data_anchors = [
                chunk for chunk in vector_store.chunks
                if re.search(r"dataset|cohort|subjects?|samples?|scans?", chunk.text, re.IGNORECASE)
                and re.search(usage_pattern, chunk.text, re.IGNORECASE)
                and (
                    stage_name == "pretraining datasets"
                    or re.search(r"evaluat|test|validat|fine[ -]?tun|task|experiment", chunk.text, re.IGNORECASE)
                )
            ]
            anchor_ids = {chunk.chunk_id for chunk in data_anchors}
            combined_chunks = data_anchors + [
                chunk for chunk in combined_chunks if chunk.chunk_id not in anchor_ids
            ]
        elif stage_name == "methodology and architecture":
            architecture_anchors = [
                chunk for chunk in vector_store.chunks
                if re.search(
                    r"(?:proposed|our) (?:model|method|approach|system|framework|architecture) (?:consists|comprises|uses|includes|contains)|(?:model|method|approach|system|framework) consists of",
                    chunk.text,
                    re.IGNORECASE
                )
            ]
            architecture_ids = {chunk.chunk_id for chunk in architecture_anchors}
            combined_chunks = architecture_anchors + [
                chunk for chunk in combined_chunks if chunk.chunk_id not in architecture_ids
            ]
        elif stage_name == "experimental findings":
            quantitative_anchors = [
                chunk for chunk in vector_store.chunks
                if re.search(r"\b\d+(?:[,.]\d+)*(?:%|\b)", chunk.text)
                and re.search(
                    r"accuracy|precision|recall|f1\b|auc\b|score|error|loss|metric|performance|improv|reduc|increase|decrease|sample|parameter|runtime|latency|throughput|result|outperform",
                    chunk.text,
                    re.IGNORECASE
                )
            ]
            quantitative_ids = {chunk.chunk_id for chunk in quantitative_anchors}
            combined_chunks = quantitative_anchors + [
                chunk for chunk in combined_chunks if chunk.chunk_id not in quantitative_ids
            ]
        elif stage_name == "limitations, future scope and conclusion":
            conclusion_chunks = [
                chunk for chunk in vector_store.chunks
                if any(term in (chunk.heading or "").lower()
                       for term in ("conclusion", "limitations", "future work", "future directions"))
            ]
            conclusion_ids = {chunk.chunk_id for chunk in conclusion_chunks}
            combined_chunks = conclusion_chunks + [
                chunk for chunk in combined_chunks
                if chunk.chunk_id not in conclusion_ids
            ]
        elif stage_name == "contributions":
            explicit_contribution_chunks = [
                chunk for chunk in vector_store.chunks
                if (
                    "main contributions" in chunk.text.lower()
                    or re.search(
                        r"(?:^|\n)\s*[1-5][).]\s*(?:we propose|we develop|we introduce|our study|to the best of our knowledge|upon evaluating)",
                        f"{chunk.heading}\n{chunk.text}",
                        re.IGNORECASE
                    )
                )
            ]
            contribution_ids = {chunk.chunk_id for chunk in explicit_contribution_chunks}
            combined_chunks = explicit_contribution_chunks + [
                chunk for chunk in combined_chunks
                if chunk.chunk_id not in contribution_ids
            ]

        preferred_headings = {
            "methodology and architecture": [
                "proposed method", "architecture", "pretraining", "experimental settings"
            ],
            "pretraining datasets": [
                "proposed method", "pretraining", "experimental settings", "dataset"
            ],
            "evaluation datasets": [
                "experimental settings", "cohort", "target tasks", "downstream", "dataset"
            ],
            "experimental findings": ["results", "experiments", "target tasks"],
            "contributions": ["proposed method", "contributions", "abstract", "conclusion"],
            "limitations, future scope and conclusion": ["conclusion", "limitations", "future"]
        }.get(stage_name, [])
        if preferred_headings:
            combined_chunks.sort(
                key=lambda chunk: sum(
                    term in (chunk.heading or "").lower()
                    for term in preferred_headings
                ),
                reverse=True
            )

        if not combined_chunks:
            raise ValueError(
                f"No chunks retrieved for stage: {stage_name}"
            )

        # Interleaving above reserves evidence for every query category.
        context_limit = 14000 if "datasets" in stage_name else 12000 if "methodology" in stage_name else 10000
        stage_contexts[stage_name] = format_context(combined_chunks)[:context_limit]

        print(
            f"Retrieved {len(combined_chunks)} balanced chunks "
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

    all_results = retrieve_all_categories(vector_store)
    retrieved_chunks = select_chunks(all_results, vector_store)

    if not retrieved_chunks:
        raise ValueError("No relevant chunks were retrieved.")

    print("\nCreating separate contexts for extraction stages...")

    stage_contexts = build_stage_contexts(vector_store, all_results)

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
            "context_words_estimate": total_context_words,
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
