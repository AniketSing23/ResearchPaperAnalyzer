
TOP_K = 28
PER_QUERY_K = 12

RESEARCH_QUERIES = [
    (
        "title_abstract",
        "Locate the paper title and abstract. Return the authors' stated objective, motivation, and summary claims."
    ),
    (
        "objective",
        "Locate the study aim and research questions in the abstract, introduction, and contributions. Prefer statements about this paper's own proposed study."
    ),
    (
        "problem",
        "Locate the problem and research gap motivating this study. Distinguish background shortcomings of prior work from limitations of the proposed method."
    ),
    (
        "methodology",
        "Locate the paper's own proposed method and workflow, including model components, pretraining objectives and losses, training stages, and downstream fine-tuning. Exclude related work and baselines."
    ),
    (
        "architecture",
        "Locate the proposed architecture and its components, including encoders, transformer, fusion or reconstruction, and prediction head. Exclude comparison architectures."
    ),
    (
        "pretraining_dataset",
        "Locate the dataset section and identify every dataset actually used to pretrain the proposed model, with names, counts, population, modalities, and pretraining task. Exclude cited datasets and comparison baselines."
    ),
    (
        "evaluation_dataset",
        "Locate experimental settings and identify every dataset actually used to fine-tune or evaluate the proposed model, with task, count or split, and modalities. Exclude datasets only mentioned in related work."
    ),
    (
        "algorithms",
        "Locate algorithms, neural architectures, losses, and technical components used by the proposed method itself. Separate proposed components from baselines, cited methods, and datasets mentioned only in related work."
    ),
    (
        "experiments",
        "Locate experimental settings for this paper's own method, including training configuration, evaluation protocol, datasets actually used, tasks, and metrics."
    ),
    (
        "results",
        "Locate the paper's result tables, captions, and result discussion. Extract exact numerical metrics and parameter reductions, each attached to the correct task and comparison. Do not transfer values between tasks."
    ),
    (
        "contributions",
        "Locate contributions explicitly claimed for this paper's own method. Exclude background, related work, baseline descriptions, and cited-paper contributions."
    ),
    (
        "limitations",
        "Locate limitations explicitly acknowledged by the authors for their own proposed method. Do not report general challenges or limitations of prior work as this paper's limitations. If none are stated, report that they are not specified."
    ),
    (
        "future_scope",
        "Locate future work explicitly proposed by the authors for this study. Exclude bibliography entries, author biographies, completed experiments, ablations, and general possibilities not stated as future work. If none are stated, report that they are not specified."
    ),
    (
        "conclusion",
        "Locate the conclusion section and extract the authors' final claims about their own method and evaluated tasks. Exclude references and baseline summaries."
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
    queries = [query for _, query in RESEARCH_QUERIES]
    batch_results = vector_store.search_many(queries, top_k=PER_QUERY_K)
    for (category, _), results in zip(RESEARCH_QUERIES, batch_results):
        print(f"Searching category: {category}")
        category_results[category] = results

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


def select_stage_chunks(categories, category_results, per_category=4):
    """Interleave category rankings so one query cannot crowd out a stage."""
    selected = []
    seen = set()
    for rank in range(per_category):
        for category in categories:
            chunks = category_results.get(category, [])
            if rank >= len(chunks):
                continue
            chunk = chunks[rank]
            if chunk.chunk_id not in seen:
                selected.append(chunk)
                seen.add(chunk.chunk_id)
    return selected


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
