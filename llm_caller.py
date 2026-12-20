
import json
import requests

MODEL = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434/api/generate"
TIMEOUT = 900
MAX_RETRIES = 2

MISSING = "Not specified in the provided excerpts"

SCHEMA = {
    "title": "",
    "research_objective": "",
    "problem_statement": "",
    "methodology": "",
    "algorithms_and_technologies": [],
    "dataset": "",
    "key_findings": [],
    "contributions": [],
    "limitations": [],
    "future_scope": [],
    "conclusion": ""
}


SYSTEM_PROMPT = f"""
You are a precise research paper information extraction system.

Extract information ONLY from the supplied research paper excerpts.

STRICT RULES:
1. Never invent information or use outside knowledge.
2. Preserve dataset names, sample counts, metrics and technical terms.
3. Separate pretraining datasets from evaluation datasets.
4. Separate proposed model components from comparison baselines.
5. Do not infer limitations or future work.
6. Use exactly "{MISSING}" when information is unavailable.
7. Do not repeat the same information.
8. Keep every answer concise and factual.
9. Follow the requested JSON schema exactly.
10. Never generate unnecessarily long explanations.
"""


def get_client():
    try:
        response = requests.get(
            "http://localhost:11434/api/tags",
            timeout=10
        )
        response.raise_for_status()

        models = [
            item.get("name", "")
            for item in response.json().get("models", [])
        ]

        if not any(
            name == MODEL or name.startswith(MODEL + ":")
            for name in models
        ):
            raise RuntimeError(
                f"Model {MODEL} is not installed. "
                f"Run: ollama pull {MODEL}"
            )

        return requests.Session()

    except requests.RequestException as error:
        raise RuntimeError(
            "Cannot connect to Ollama. Make sure Ollama is running."
        ) from error


def make_schema(fields):
    properties = {}

    for key, field_type in fields.items():
        if field_type == "array":
            properties[key] = {
                "type": "array",
                "items": {"type": "string"}
            }
        else:
            properties[key] = {"type": "string"}

    return {
        "type": "object",
        "properties": properties,
        "required": list(fields.keys()),
        "additionalProperties": False
    }


def parse_json_response(answer):
    if not answer:
        raise ValueError("Ollama returned an empty response.")

    try:
        result = json.loads(answer.strip())

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Could not parse Ollama response as JSON: {error}"
        ) from error

    if not isinstance(result, dict):
        raise ValueError("Response is not a JSON object.")

    return result


def call_llm(client, task, context, output_schema):

    if not isinstance(context, str) or not context.strip():
        raise ValueError("Research paper context is empty.")

    prompt = f"""
TASK:
{task}

PAPER EXCERPTS:
{context}

INSTRUCTIONS:
- Extract only facts explicitly supported by the excerpts.
- Keep every string field to a maximum of 2 sentences.
- Keep array items short and factual.
- Do not repeat information.
- Do not write lengthy explanations.
- If information is unavailable, write "{MISSING}".
- Return only the required JSON object.
"""

    required_fields = output_schema["required"]

    if len(required_fields) <= 3:
        max_tokens = 512
    else:
        max_tokens = 1000

    for attempt in range(1, MAX_RETRIES + 1):

        payload = {
            "model": MODEL,
            "system": SYSTEM_PROMPT,
            "prompt": prompt,
            "stream": False,
            "format": output_schema,
            "options": {
                "num_ctx": 8192,
                "num_predict": max_tokens,
                "temperature": 0,
                "repeat_penalty": 1.15
            }
        }

        try:
            response = client.post(
                OLLAMA_URL,
                json=payload,
                timeout=TIMEOUT
            )

            response.raise_for_status()

            response_data = response.json()
            answer = response_data.get("response", "").strip()

            print("\n========== OLLAMA DIAGNOSTICS ==========")
            print("Attempt:", attempt)
            print("Done:", response_data.get("done"))
            print("Done reason:", response_data.get("done_reason"))
            print("Output tokens:", response_data.get("eval_count"))
            print("Response length:", len(answer))
            print("========================================\n")

            if not answer:
                raise ValueError("Ollama returned an empty response.")

            if response_data.get("done_reason") == "length":
                raise ValueError("Output reached the generation token limit.")

            result = parse_json_response(answer)

            missing_keys = [
                key for key in required_fields
                if key not in result
            ]

            if missing_keys:
                raise ValueError(
                    f"Missing JSON fields: {missing_keys}"
                )

            for key, field_type in (
                (key, output_schema["properties"][key]["type"])
                for key in required_fields
            ):
                if field_type == "string" and not isinstance(result[key], str):
                    raise ValueError(f"Invalid data type for field: {key}")

                if field_type == "array" and (
                    not isinstance(result[key], list)
                    or not all(isinstance(item, str) for item in result[key])
                ):
                    raise ValueError(f"Invalid data type for field: {key}")

            return result

        except (ValueError, requests.Timeout) as error:

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Extraction failed after {MAX_RETRIES} attempts: "
                    f"{error}"
                ) from error

            print(
                f"Invalid response on attempt {attempt}. Retrying..."
            )

        except requests.RequestException as error:

            raise RuntimeError(
                f"Ollama API request failed: {error}"
            ) from error

    raise RuntimeError("LLM extraction failed.")


def extract_stage(client, stage_name, task, context, fields):

    print(f"\nExtracting {stage_name}...")

    output_schema = make_schema(fields)

    return call_llm(
        client,
        task,
        context,
        output_schema
    )


def normalize_string(value):

    if isinstance(value, str) and value.strip():
        return value.strip()

    return MISSING


def normalize_list(value):

    if isinstance(value, list):

        cleaned = [
            str(item).strip()
            for item in value
            if str(item).strip()
        ]

        return cleaned if cleaned else [MISSING]

    if isinstance(value, str) and value.strip():
        return [value.strip()]

    return [MISSING]


def get_stage_context(contexts, stage_name):

    if not isinstance(contexts, dict):
        raise TypeError(
            "Expected a dictionary of category-specific contexts."
        )

    context = contexts.get(stage_name, "")

    if not isinstance(context, str) or not context.strip():
        raise ValueError(
            f"No relevant passages found for '{stage_name}'."
        )

    return context


def call(client, contexts):

    if not isinstance(contexts, dict) or not contexts:
        raise ValueError(
            "Stage-specific research paper contexts are empty."
        )

    analysis = dict(SCHEMA)

    stages = [

        (
            "title and research objectives",
            """
Extract the exact paper title, main research objective,
research problem and research gap.

Keep the research objective and problem statement concise.
Do not repeat the same explanation.
""",
            {
                "title": "string",
                "research_objective": "string",
                "problem_statement": "string"
            }
        ),

        (
            "methodology and architecture",
            """
Extract the proposed model, architecture, model components,
their roles, processing workflow, training and pretraining stages,
loss functions, learning techniques, algorithms and technologies.

Only include components belonging to the proposed approach.
Exclude comparison baselines and unrelated cited papers.
""",
            {
                "methodology": "string",
                "algorithms_and_technologies": "array"
            }
        ),

        (
            "datasets",
            """
Identify every dataset actually used in the research.

Separate pretraining datasets from downstream evaluation datasets.
Include dataset names, sample counts, splits, tasks and modalities
where available.

Do not confuse datasets mentioned as examples or in cited papers
with datasets actually used in the experiments.

Include dataset names even when sample counts are unavailable.
""",
            {
                "dataset": "string"
            }
        ),

        (
            "experimental findings and contributions",
            """
Extract important experimental findings, numerical results,
evaluation metrics, task-specific comparisons and contributions
explicitly claimed by the authors.

Preserve numerical values and explain which task each result belongs to.
Do not generalize results from one task to another.
""",
            {
                "key_findings": "array",
                "contributions": "array"
            }
        ),

        (
            "limitations, future scope and conclusion",
            """
Extract limitations explicitly acknowledged by the authors,
future work explicitly mentioned by the authors, and the actual
conclusion of the paper.

Do not infer limitations or suggest your own improvements.
Do not interpret completed experiments or ablation studies as future work.

If explicit limitations or future work are absent, use:
Not specified in the provided excerpts.
""",
            {
                "limitations": "array",
                "future_scope": "array",
                "conclusion": "string"
            }
        )
    ]

    for stage_name, task, fields in stages:

        context = get_stage_context(contexts, stage_name)

        print(
            f"Context for this stage: "
            f"{len(context.split())} words"
        )

        try:

            result = extract_stage(
                client,
                stage_name,
                task,
                context,
                fields
            )

            for key in fields:
                analysis[key] = result[key]

        except Exception as error:

            raise RuntimeError(
                f"Extraction failed during '{stage_name}': {error}"
            ) from error

    string_fields = [
        "title",
        "research_objective",
        "problem_statement",
        "methodology",
        "dataset",
        "conclusion"
    ]

    array_fields = [
        "algorithms_and_technologies",
        "key_findings",
        "contributions",
        "limitations",
        "future_scope"
    ]

    for key in string_fields:
        analysis[key] = normalize_string(analysis[key])

    for key in array_fields:
        analysis[key] = normalize_list(analysis[key])

    return json.dumps(
        analysis,
        indent=2,
        ensure_ascii=False
    )
