
TOP_K = 20
PER_QUERY_K = 5

RESEARCH_QUERIES = [
    (
        "title_abstract",
        "Find the exact title of this paper, its abstract, and the authors' summary."
    ),
    (
        "objective",
        "Find the main research objective, aims, and research questions of the proposed study."
    ),
    (
        "problem",
        "Find the research problem, motivation, limitations of existing approaches, and research gap."
    ),
    (
        "methodology",
        "Find the proposed methodology, workflow, pretraining strategy, training stages, and downstream fine-tuning process."
    ),
    (
        "architecture",
        "Find the proposed model architecture, its components, their functions, and how the components interact."
    ),
    (
        "pretraining_dataset",
        "Find datasets actually used to pretrain the proposed model. Look for dataset names, number of subjects, sample counts, and pretraining tasks. Exclude datasets only mentioned in related work."
    ),
    (
        "evaluation_dataset",
        "Find datasets actually used to evaluate or fine-tune the proposed model. Identify dataset names, sample counts, train and validation splits, modalities, and downstream tasks. Exclude datasets only mentioned in related work."
    ),
    (
        "algorithms",
        "Find only algorithms, neural network architectures, loss functions, and technical components actually used in the proposed method. Exclude cited papers, comparison baselines, and unrelated methods."
    ),
    (
        "experiments",
        "Find the experimental setup of the proposed method, including training configuration, evaluation protocols, datasets, tasks, and evaluation metrics."
    ),
    (
        "results",
        "Find experimental results reported by the authors, including numerical values, performance metrics, parameter reductions, and task-specific comparisons. Prioritize result tables and their explanations."
    ),
    (
        "contributions",
        "Find the novel contributions of the proposed research explicitly stated by the authors. Exclude general background and contributions of cited studies."
    ),
    (
        "limitations",
        "Find only limitations or weaknesses of the proposed Medical Transformer framework explicitly acknowledged by the authors. Exclude limitations of previous methods and general research challenges."
    ),
    (
        "future_scope",
        "Find future work, future research directions, and improvements explicitly proposed by the authors. Exclude completed experiments and ablation studies."
    ),
    (
        "conclusion",
        "Find the paper's actual conclusion, final findings, and claims about the proposed method."
    )
]


def retrieve_category(vector_store, category, query, top_k=PER_QUERY_K):
    results = vector_store.search(query, top_k=top_k)

    return [
        {
            "chunk": chunk,
            "category": category,
            "rank": rank
        }
        for rank, chunk in enumerate(results, start=1)
    ]


def retrieve_all_categories(vector_store):
    category_results = {}

    for category, query in RESEARCH_QUERIES:
        print(f"Searching category: {category}")

        results = retrieve_category(
            vector_store,
            category,
            query,
            top_k=PER_QUERY_K
        )

        category_results[category] = [
            item["chunk"] for item in results
        ]

    return category_results


def select_chunks(category_results, vector_store, top_k=TOP_K):
    candidates = {}

    for category, chunks in category_results.items():

        for rank, chunk in enumerate(chunks, start=1):

            chunk_id = chunk.chunk_id

            if chunk_id not in candidates:
                candidates[chunk_id] = {
                    "chunk": chunk,
                    "score": 0.0,
                    "categories": set()
                }

            candidates[chunk_id]["score"] += 1.0 / rank
            candidates[chunk_id]["categories"].add(category)

    selected = []
    selected_ids = set()

    def add_chunk(chunk):
        if chunk.chunk_id not in selected_ids:
            selected.append(chunk)
            selected_ids.add(chunk.chunk_id)

    # Include the first-page abstract or summary.
    first_page_chunks = [
        chunk for chunk in vector_store.chunks
        if chunk.page_start <= 1 <= chunk.page_end
    ]

    abstract_chunk = None

    for chunk in first_page_chunks:
        text = (chunk.text or "").lower()
        heading = (chunk.heading or "").lower()

        if (
            "abstract" in heading
            or "abstract" in text[:500]
            or "summary" in heading
        ):
            abstract_chunk = chunk
            break

    if abstract_chunk:
        add_chunk(abstract_chunk)
    elif first_page_chunks:
        add_chunk(first_page_chunks[0])

    # Ensure important research categories receive representation.
    priority_categories = [
        "methodology",
        "architecture",
        "pretraining_dataset",
        "evaluation_dataset",
        "algorithms",
        "experiments",
        "results",
        "contributions",
        "limitations",
        "future_scope",
        "conclusion"
    ]

    for category in priority_categories:

        chunks = category_results.get(category, [])

        if chunks:
            add_chunk(chunks[0])

    # Fill remaining slots using reciprocal-rank relevance.
    ranked_candidates = sorted(
        candidates.values(),
        key=lambda item: (
            item["score"],
            len(item["categories"])
        ),
        reverse=True
    )

    for item in ranked_candidates:

        if len(selected) >= top_k:
            break

        add_chunk(item["chunk"])

    # Preserve the relevance order instead of sorting by page.
    return selected[:top_k]


def retrieve(vector_store):
    print("\nRetrieving research sections...")

    category_results = retrieve_all_categories(vector_store)

    selected = select_chunks(
        category_results,
        vector_store,
        top_k=TOP_K
    )

    print(f"\nRetrieved {len(selected)} unique chunks.")

    return selected


def retrieve_for_category(vector_store, category):
    query_map = dict(RESEARCH_QUERIES)

    if category not in query_map:
        raise ValueError(
            f"Unknown retrieval category: {category}"
        )

    results = vector_store.search(
        query_map[category],
        top_k=PER_QUERY_K
    )

    return results


def format_context(chunks):
    context_parts = []

    for i, chunk in enumerate(chunks, start=1):

        heading = chunk.heading or "General Section"

        context_parts.append(
            f"""
[Passage {i}]
Pages: {chunk.page_start}-{chunk.page_end}
Section: {heading}

{chunk.text}
"""
        )

    return "\n".join(context_parts)


def format_category_context(category_chunks):
    context_parts = []
    seen_chunks = set()
    passage_number = 1

    for category, chunks in category_chunks.items():

        context_parts.append(
            f"\n========== {category.upper()} ==========\n"
        )

        for chunk in chunks:

            if chunk.chunk_id in seen_chunks:
                continue

            seen_chunks.add(chunk.chunk_id)

            heading = chunk.heading or "General Section"

            context_parts.append(
                f"""
[Passage {passage_number}]
Pages: {chunk.page_start}-{chunk.page_end}
Section: {heading}
Retrieval category: {category}

{chunk.text}
"""
            )

            passage_number += 1

    return "\n".join(context_parts)
