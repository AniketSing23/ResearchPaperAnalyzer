
import json
import re
import requests

MODEL = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434/api/generate"
TIMEOUT = 900
MAX_RETRIES = 2

MISSING = "Not specified in the provided paper"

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
    analysis_properties = {}

    for key, field_type in fields.items():
        if field_type == "array":
            analysis_properties[key] = {
                "type": "array",
                "items": {"type": "string"}
            }
        else:
            analysis_properties[key] = {"type": "string"}

    evidence_properties = {
        key: {"type": "array", "items": {"type": "string"}}
        for key in fields
    }

    return {
        "type": "object",
        "properties": {
            "analysis": {
                "type": "object",
                "properties": analysis_properties,
                "required": list(fields.keys()),
                "additionalProperties": False
            },
            "evidence": {
                "type": "object",
                "properties": evidence_properties,
                "required": list(fields.keys()),
                "additionalProperties": False
            }
        },
        "required": ["analysis", "evidence"],
        "additionalProperties": False
    }


def normalize_for_match(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def find_title_source_excerpt(title, context):
    """Find a complete title in retrieved text across PDF line wrapping."""
    def title_key(text):
        characters = []
        for position, original_character in enumerate(text):
            character = original_character.lower()
            decimal_point = (
                character == "."
                and position > 0
                and position + 1 < len(text)
                and text[position - 1].isdigit()
                and text[position + 1].isdigit()
            )
            if (character.isascii() and character.isalnum()) or decimal_point:
                characters.append(character)
        return "".join(characters)

    compact_title = title_key(title)
    compact_context_chars = []
    source_positions = []
    for position, original_character in enumerate(context):
        character = original_character.lower()
        decimal_point = (
            character == "."
            and position > 0
            and position + 1 < len(context)
            and context[position - 1].isdigit()
            and context[position + 1].isdigit()
        )
        if (character.isascii() and character.isalnum()) or decimal_point:
            compact_context_chars.append(character)
            source_positions.append(position)

    if not compact_title:
        return None
    compact_context = "".join(compact_context_chars)
    match_start = compact_context.find(compact_title)
    if match_start < 0:
        return None
    match_end = match_start + len(compact_title) - 1
    return context[source_positions[match_start]:source_positions[match_end] + 1]


def claim_has_context_support(claim, context):
    claim_terms = {
        term for term in re.findall(r"[a-z0-9]+", claim.lower())
        if len(term) > 2 and term not in {
            "the", "and", "for", "with", "from", "that", "this", "their",
            "using", "used", "paper", "proposed", "method", "study", "task",
            "model", "approach", "authors", "result", "results"
        }
    }
    context_terms = set(re.findall(r"[a-z0-9]+", context.lower()))
    # Require substantially more lexical support than a few shared topic words.
    # This is a lightweight check, not a semantic proof of factuality.
    if claim_terms and len(claim_terms & context_terms) / len(claim_terms) < 0.60:
        return False

    claim_numbers = {
        token.replace(",", "")
        for token in re.findall(r"(?<!\w)\d[\d,]*(?:\.\d+)?%?", claim)
    }
    context_numbers = {
        token.replace(",", "")
        for token in re.findall(r"(?<!\w)\d[\d,]*(?:\.\d+)?%?", context)
    }
    return claim_numbers.issubset(context_numbers)


def _evidence_sentences(context):
    """Yield source sentences while preserving their exact retrieved spelling."""
    for passage in re.split(r"(?=\[Passage\s+\d+\])", context):
        body = re.sub(r"^.*?Section:.*?\n", "", passage, count=1, flags=re.DOTALL)
        body = re.sub(r"^\s*\[Passage\s+\d+\]\s*", "", body)
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", body):
            sentence = sentence.strip()
            if sentence and not sentence.startswith(("Pages:", "Section:", "Retrieval category:")):
                yield sentence


def find_verbatim_evidence(claim, context, limit=4):
    """Select exact source sentences that best cover a claim's content words."""
    claim_terms = {
        term for term in re.findall(r"[a-z0-9]+", claim.lower())
        if len(term) > 2 and term not in {
            "the", "and", "for", "with", "from", "that", "this", "their",
            "using", "used", "paper", "proposed", "method", "study", "task",
            "model", "approach", "authors", "result", "results"
        }
    }
    if not claim_terms:
        return []
    ranked = []
    for sentence in _evidence_sentences(context):
        terms = set(re.findall(r"[a-z0-9]+", sentence.lower()))
        overlap = len(claim_terms & terms)
        if overlap:
            ranked.append((overlap, sentence))
    ranked.sort(key=lambda item: item[0], reverse=True)
    selected = []
    covered = set()
    for _, sentence in ranked:
        terms = set(re.findall(r"[a-z0-9]+", sentence.lower()))
        if sentence not in selected and len(terms & claim_terms - covered):
            selected.append(sentence)
            covered.update(terms & claim_terms)
        if len(selected) >= limit or len(covered) / len(claim_terms) >= 0.9:
            break
    return selected


def extract_dataset_statements(context, dataset_role):
    """Return source statements that explicitly connect data to a study role."""
    passages = re.split(r"(?=\[Passage\s+\d+\])", context)
    statements = []
    for passage in passages:
        heading_match = re.search(r"^Section:\s*(.+)$", passage, re.MULTILINE)
        heading = heading_match.group(1).lower() if heading_match else ""
        if any(term in heading for term in ("related work", "fully supervised pretraining", "references")):
            continue

        if dataset_role == "pretraining":
            role_match = any(term in heading for term in (
                "proposed method", "methodology", "experimental setting", "pretrain",
                "data", "dataset", "training", "model"
            ))
            role_match = role_match and bool(re.search(
                r"pretrain(?:ed|ing)?|pre-training|training corpus|training dataset|"
                r"(?:we|our study) (?:collected|compiled|assembled|used)|trained on|"
                r"data were collected|used for training",
                passage, re.IGNORECASE
            ))
        else:
            role_match = any(term in heading for term in (
                "experimental", "cohort", "target task", "downstream", "evaluation",
                "test", "validation", "dataset", "data", "results"
            ))
            role_match = role_match and bool(re.search(
                r"evaluat(?:e|ed|ion)|test(?:ed|ing)?|validat(?:e|ed|ion)|fine[ -]?tun(?:e|ed|ing)|"
                r"we (?:used|evaluated|tested|applied)|data were used|samples?",
                passage,
                re.IGNORECASE
            ))
        if not role_match:
            continue

        body = re.sub(r"^.*?Section:.*?\n", "", passage, count=1, flags=re.DOTALL)
        sentences = re.split(
            r"(?<=[.!?])\s+(?=[A-Z0-9])|\s+(?=[a-z]\)\s)",
            body
        )
        for sentence in sentences:
            sentence = re.sub(r"\s+", " ", sentence).strip()
            if not sentence or re.match(r"^(?:\[\d+\]|https?://)", sentence):
                continue
            has_data_term = bool(re.search(
                r"dataset|data set|subjects?|samples?|cohort|scans?", sentence, re.IGNORECASE
            ))
            if dataset_role == "pretraining":
                has_role_term = bool(re.search(
                    r"pretrain(?:ed|ing)?|pre-training|training corpus|training dataset|"
                    r"(?:we|our study) (?:collected|compiled|assembled|used)|trained on|"
                    r"data were collected|used for training",
                    sentence, re.IGNORECASE
                ))
            else:
                has_role_term = bool(re.search(
                    r"evaluat(?:e|ed|ion)|test(?:ed|ing)?|validat(?:e|ed|ion)|fine[ -]?tun(?:e|ed|ing)|"
                    r"we (?:used|evaluated|tested|applied)|data were used|samples?",
                    sentence,
                    re.IGNORECASE
                ))
            if has_data_term and has_role_term:
                sentence = re.sub(r"\s*\[\d+\]", "", sentence)
                sentence = re.sub(r"(?<=dataset)\.\d+\b", ".", sentence, flags=re.IGNORECASE)
                if normalize_for_match(sentence) not in {
                    normalize_for_match(item) for item in statements
                }:
                    statements.append(sentence)

    return statements[:6]


def extract_method_statements(context):
    passages = re.split(r"(?=\[Passage\s+\d+\])", context)
    sentences = []
    for passage in passages:
        heading_match = re.search(r"^Section:\s*(.+)$", passage, re.MULTILINE)
        heading = heading_match.group(1).lower() if heading_match else ""
        background_heading = any(term in heading for term in (
            "related work", "fully supervised pretraining", "self-supervised pretraining",
            "literature review", "background"
        ))
        heading_is_relevant = any(term in heading for term in (
            "proposed", "method", "approach", "framework", "system", "architecture",
            "model", "algorithm", "training", "implementation", "design", "experiment"
        )) and not background_heading
        if not heading_is_relevant and not re.search(
            r"(?:proposed|our) (?:model|method|approach|system|framework) (?:uses|used|includes|consists|comprises)|"
            r"(?:model|method|approach|system|framework) consists of",
            passage,
            re.IGNORECASE
        ):
            continue
        body = re.sub(r"^.*?Section:.*?\n", "", passage, count=1, flags=re.DOTALL)
        parts = re.split(
            r"(?<=[.!?])\s+(?=[A-Z0-9])|(?<=\.\d)\s+(?=[A-Z])",
            body
        )
        for sentence in parts:
            sentence = re.sub(r"\s+", " ", sentence).strip()
            sentence = re.sub(r"(?<=\w)-\s+(?=[a-z])", "", sentence)
            if sentence and sentence[0].islower():
                continue
            sentence = re.sub(r"\s*\d+https?://\S+", "", sentence)
            sentence = re.sub(r"https?://\S+", "", sentence).strip()
            if sentence and sentence not in sentences:
                sentences.append(sentence)

    patterns = [
        r"architecture|component|encoder|decoder|network|system|framework|pipeline|algorithm|workflow",
        r"data collection|pretrain|training|fine.tun|optimization|objective|loss|procedure|protocol",
        r"feature|representation|embedding|attention|classifier|prediction|inference|implementation",
        r"(?:we|our method|the proposed) (?:use|apply|employ|train|optimize|combine|integrate)"
    ]
    selected = []
    for sentence in sentences:
        heading_is_baseline = bool(re.search(
            r"related work|fully supervised pretraining|comparison|baseline|references|bibliography",
            sentence,
            re.IGNORECASE
        ))
        if heading_is_baseline:
            continue
        if any(re.search(pattern, sentence, re.IGNORECASE) for pattern in patterns):
            if len(sentence) >= 45 and sentence not in selected:
                selected.append(sentence)
    return selected[:8]


def extract_method_components(context):
    statements = extract_method_statements(context)
    components = []
    patterns = [
        r"\b(?:ResNet|DenseNet|U-Net|UNet|ViT|Swin\s+UNETR)(?:[- ]?\d+)?\b",
        r"\bconvolutional encoder\b",
        r"\btransformer encoder\b",
        r"\b[A-Za-z-]+ loss\b",
        r"\bmasked [A-Za-z -]{0,45}prediction\b",
        r"\bmultiview approach\b",
        r"\bself-supervised learning\b",
        r"\b(?:Adam|SGD|AdamW)(?: optimizer)?\b",
        r"\bPyTorch\b",
        r"\b(?:sinusoidal|positional) encoding\b",
        r"\battention mechanism\b"
    ]
    for statement in statements:
        for pattern in patterns:
            for match in re.finditer(pattern, statement, re.IGNORECASE):
                component = re.sub(r"\s+", " ", match.group(0)).strip()
                if component and component.lower() not in {x.lower() for x in components}:
                    components.append(component)
    return components


def extract_contribution_statements(context):
    statements = []
    passages = re.split(r"(?=\[Passage\s+\d+\])", context)
    for passage in passages:
        section_match = re.search(r"^Section:\s*(.+)$", passage, re.MULTILINE)
        body = re.sub(r"^.*?Section:.*?\n", "", passage, count=1, flags=re.DOTALL)
        section = section_match.group(1).strip() if section_match else ""
        contribution_cue = bool(
            re.search(r"\bmain contributions?(?: of this work)?\s+(?:are|include)\b", body, re.IGNORECASE)
            or re.search(r"\bcontributions?\b", section, re.IGNORECASE)
        )
        body = re.sub(r"^.*?main contributions?(?: of this work)?\s+(?:are|include)\s+as follows\.?", "", body,
                      count=1, flags=re.IGNORECASE | re.DOTALL)
        numbered_heading = bool(
            section_match and re.match(r"\s*\d+[).]", section)
        )
        if numbered_heading:
            item = section + " " + body
            if re.search(
                r"\b(?:we|our study|our work)\s+(?:propose|present|introduce|develop|contribute|demonstrate|show)\b|"
                r"to the best of our knowledge|upon evaluating",
                item,
                re.IGNORECASE
            ):
                items = [item]
            else:
                items = []
        else:
            items = re.split(r"(?=\b\d+[\)\.])", body) if contribution_cue else []
        for item in items:
            item = re.sub(r"\s+", " ", item).strip()
            if re.match(r"^\d+[\)\.]", item):
                item = re.sub(r"^\d+[\)\.]\s*", "", item)
                if len(item) > 40 and item not in statements and not re.search(
                    r"fully supervised|comparison|baseline", item, re.IGNORECASE
                ):
                    statements.append(item)
        if contribution_cue and not numbered_heading:
            for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", body):
                sentence = re.sub(r"\s+", " ", sentence).strip()
                if (len(sentence) > 40
                        and re.search(r"\b(?:we|our work|our study)\s+(?:propose|present|introduce|develop|contribute|demonstrate|show)\b", sentence, re.IGNORECASE)
                        and not re.search(r"fully supervised|comparison|baseline|related work", sentence, re.IGNORECASE)
                        and sentence not in statements):
                    statements.append(sentence)
    return statements[:5]


def validate_contribution_support(contributions, context):
    """Require each extracted contribution to occur as a complete source phrase."""
    normalized_context = normalize_for_match(context)
    for claim in contributions:
        normalized_claim = normalize_for_match(claim)
        if normalized_claim and normalized_claim not in normalized_context:
            raise ValueError("Contribution claim is not supported by the retrieved source text.")


def extract_future_statements(context):
    markers = re.compile(
        r"future work|future research|future directions|in future|we plan|we will investigate|can be applied to other|could be applied to other|may be applied to other|potential application",
        re.IGNORECASE
    )
    statements = []
    passages = re.split(r"(?=\[Passage\s+\d+\])", context)
    for passage in passages:
        heading_match = re.search(r"^Section:\s*(.+)$", passage, re.MULTILINE)
        heading = heading_match.group(1).lower() if heading_match else ""
        if not any(term in heading for term in ("conclusion", "future", "limitations")):
            continue
        body = re.sub(r"^.*?Section:.*?\n", "", passage, count=1, flags=re.DOTALL)
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", body):
            sentence = re.sub(r"\s+", " ", sentence).strip()
            if (markers.search(sentence) and sentence not in statements
                    and not is_bibliography_text(sentence)):
                statements.append(sentence)
    return statements


def is_bibliography_text(text):
    text = text.strip()
    return bool(
        re.match(r"^(?:\[\s*\d+\s*\]|\d+[.)])\s+", text)
        or re.search(r"https?://|doi\s*:\s*10\.|\b(?:vol\.?|pp?\.?|no\.?)\s*\d", text, re.IGNORECASE)
        or re.search(r"\b(?:19|20)\d{2}\b.*\b(?:journal|conference|proceedings|transactions)\b", text, re.IGNORECASE)
    )


def extract_explicit_limitations(context):
    """Extract author-stated limits of the proposed study only."""
    statements = []
    limitation_terms = re.compile(
        r"\b(?:limitation|limitations|limited by|we could not|we were unable|remains a challenge)\b",
        re.IGNORECASE
    )
    for passage in re.split(r"(?=\[Passage\s+\d+\])", context):
        heading_match = re.search(r"^Section:\s*(.+)$", passage, re.MULTILINE)
        heading = heading_match.group(1).lower() if heading_match else ""
        if not any(term in heading for term in ("limitation", "discussion", "conclusion")):
            continue
        body = re.sub(r"^.*?Section:.*?\n", "", passage, count=1, flags=re.DOTALL)
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", body):
            sentence = re.sub(r"\s+", " ", sentence).strip()
            if (limitation_terms.search(sentence) and not is_bibliography_text(sentence)
                    and sentence not in statements):
                statements.append(sentence)
    return statements


def extract_objective_support(context):
    candidates = []
    for passage in re.split(r"(?=\[Passage\s+\d+\])", context):
        heading_match = re.search(r"^Section:\s*(.+)$", passage, re.MULTILINE)
        heading = heading_match.group(1).lower() if heading_match else ""
        if "abstract" not in heading and not re.search(r"\babstract\b", passage, re.IGNORECASE):
            continue
        body = re.sub(r"^.*?Section:.*?\n", "", passage, count=1, flags=re.DOTALL)
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", body):
            sentence = re.sub(r"\s+", " ", sentence).strip()
            if re.search(r"we propose|objective|aim|parameter.efficient|reduc\w*.*parameters?", sentence, re.IGNORECASE):
                if sentence not in candidates and not is_bibliography_text(sentence):
                    candidates.append(sentence)
    return candidates[:3]


def validate_final_analysis(analysis, contexts):
    """Enforce substantive, source-derived field values after LLM generation."""
    method_context = get_stage_context(contexts, "methodology and architecture")
    method_statements = extract_method_statements(method_context)
    if method_statements:
        source_method = " ".join(method_statements)
        if len(source_method) < 120 or not re.search(
            r"encoder|architecture|backbone|pretrain|multiview|fine.tun|masked",
            source_method,
            re.IGNORECASE
        ):
            raise ValueError("Methodology evidence exists but did not produce substantive architecture and workflow text.")
        analysis["methodology"] = source_method

    source_components = extract_method_components(method_context)
    if source_components:
        analysis["algorithms_and_technologies"] = source_components

    pretraining = extract_dataset_statements(
        get_stage_context(contexts, "pretraining datasets"), "pretraining"
    )
    evaluation = extract_dataset_statements(
        get_stage_context(contexts, "evaluation datasets"), "evaluation"
    )
    dataset_sections = []
    if pretraining:
        dataset_sections.append("Pretraining: " + " ".join(pretraining))
    if evaluation:
        dataset_sections.append("Evaluation: " + " ".join(evaluation))
    if dataset_sections:
        analysis["dataset"] = " ".join(dataset_sections)
    elif analysis["dataset"] != MISSING:
        raise ValueError("Dataset was populated without evidence distinguishing its role.")

    findings = extract_quantitative_findings(
        get_stage_context(contexts, "experimental findings")
    )
    if findings:
        analysis["key_findings"] = findings

    contributions = extract_contribution_statements(
        get_stage_context(contexts, "contributions")
    )
    if contributions:
        contribution_context = get_stage_context(contexts, "contributions")
        validate_contribution_support(contributions, contribution_context)
        analysis["contributions"] = contributions

    scope_context = get_stage_context(
        contexts, "limitations, future scope and conclusion"
    )
    limitations = extract_explicit_limitations(scope_context)
    analysis["limitations"] = limitations or [MISSING]
    future = [claim for claim in extract_future_statements(scope_context)
              if not is_bibliography_text(claim)]
    analysis["future_scope"] = future or [MISSING]

    objective_support = extract_objective_support(
        get_stage_context(contexts, "title and research objectives")
    )
    objective = analysis.get("research_objective", MISSING)
    if objective_support:
        support = " ".join(objective_support)
        if objective == MISSING:
            objective = support
        elif not re.search(r"parameter.efficient|reduce.*parameters?", objective, re.IGNORECASE):
            objective = objective.rstrip(" .") + ". " + support
        analysis["research_objective"] = objective

    # Reject bibliography-shaped future claims and placeholder-only substantive fields.
    for field in ("methodology", "dataset"):
        value = analysis.get(field, MISSING)
        if value != MISSING and len(value.strip()) < 80:
            raise ValueError(f"Final {field} field is not substantive despite available source evidence.")
    if any(is_bibliography_text(item) for item in analysis["future_scope"] if item != MISSING):
        raise ValueError("Bibliography text was classified as future scope.")
    if not analysis["contributions"] or analysis["contributions"] == [MISSING]:
        if contributions:
            raise ValueError("Available contribution evidence was not retained.")
    return analysis


def extract_quantitative_findings(context):
    statements = []
    passages = re.split(r"(?=\[Passage\s+\d+\])", context)
    for passage in passages:
        heading_match = re.search(r"^Section:\s*(.+)$", passage, re.MULTILINE)
        heading = heading_match.group(1).lower() if heading_match else ""
        if not any(term in heading for term in (
            "experiment", "result", "target task", "ablation", "parameter"
        )) and not re.search(r"\d+(?:\.\d+)?%", passage):
            continue
        body = re.sub(r"^.*?Section:.*?\n", "", passage, count=1, flags=re.DOTALL)
        parts = re.split(
            r"(?<=[.!?])\s+(?=[A-Z0-9])|\s+(?=[a-z]\)\s)",
            body
        )
        for sentence in parts:
            sentence = re.sub(r"\s+", " ", sentence).strip()
            if sentence and sentence[0].islower():
                continue
            if not re.search(r"\b\d+(?:[,.]\d+)*(?:%|\b)", sentence):
                continue
            if not re.search(
                r"accuracy|precision|recall|f1\b|auc\b|score|error|loss|metric|performance|improv|reduc|increase|decrease|sample|parameter|runtime|latency|throughput|result|outperform|\b(?:ms|seconds?|minutes?|hours?|gb|mb)\b",
                sentence,
                re.IGNORECASE
            ):
                continue
            if sentence not in statements:
                statements.append(sentence)
    return statements[:12]


def validate_grounded_result(result, context, output_schema):
    if set(result) != {"analysis", "evidence"}:
        raise ValueError("Response must contain analysis and evidence objects.")

    analysis = result["analysis"]
    evidence = result["evidence"]
    required = output_schema["properties"]["analysis"]["required"]
    if not isinstance(analysis, dict) or not isinstance(evidence, dict):
        raise ValueError("Analysis and evidence must be JSON objects.")

    normalized_context = normalize_for_match(context)
    properties = output_schema["properties"]["analysis"]["properties"]
    for key in required:
        if key not in analysis or key not in evidence:
            raise ValueError(f"Missing required field: {key}")
        value = analysis.get(key)
        quotes = evidence.get(key)
        field_type = properties[key]["type"]
        if field_type == "string" and not isinstance(value, str):
            raise ValueError(f"Invalid data type for field: {key}")
        if field_type == "array" and (
            not isinstance(value, list)
            or not all(isinstance(item, str) for item in value)
        ):
            raise ValueError(f"Invalid data type for field: {key}")
        if key == "future_scope" and isinstance(value, list):
            future_markers = re.compile(
                r"future work|future research|future directions|in future|we plan|we will investigate|can be applied to other|could be applied to other|may be applied to other|potential application",
                re.IGNORECASE
            )
            for claim in value:
                if claim != MISSING and (
                    not future_markers.search(context)
                    or not future_markers.search(claim)
                ):
                    raise ValueError("Future scope was returned without an explicit future-direction statement in the passages.")
        if not isinstance(quotes, list) or not all(isinstance(q, str) for q in quotes):
            raise ValueError(f"Evidence for {key} must be an array of strings.")

        values = value if isinstance(value, list) else [value]
        nonmissing = [v for v in values if v.strip() and v != MISSING]
        valid_quotes = []
        for quote in quotes:
            quote_text = re.sub(r"^\s*\[Passage\s+\d+\]\s*", "", quote, flags=re.IGNORECASE)
            if not quote_text.strip():
                continue
            quote_text = re.sub(
                r"^\s*Pages:\s*[\d-]+,\s*Section\s+.*?\s+-\s+",
                "",
                quote_text,
                flags=re.IGNORECASE
            )
            quote_text = quote_text.strip().strip("\"'")
            normalized_quote = normalize_for_match(quote_text)
            if len(normalized_quote) >= 12 and normalized_quote in normalized_context:
                valid_quotes.append(quote_text)
        if nonmissing:
            # The model often paraphrases evidence even under a strict schema.
            # Rebuild citations from retrieved text after checking the claim against
            # the full context, so every returned quote is guaranteed verbatim.
            rebuilt = []
            for claim in nonmissing:
                if key == "title":
                    # PDF title text is commonly line-wrapped. Validate the complete
                    # title against the full retrieved context before generic lexical
                    # and number checks, which treat harmless punctuation as meaningful.
                    exact_title = find_title_source_excerpt(claim, context)
                    if exact_title is None:
                        raise ValueError("Claim in title contains unsupported terms or numbers.")
                    rebuilt.append(exact_title)
                else:
                    if not claim_has_context_support(claim, context):
                        raise ValueError(f"Claim in {key} contains unsupported terms or numbers.")
                    quotes_for_claim = find_verbatim_evidence(claim, context)
                    if not quotes_for_claim:
                        raise ValueError(f"No verbatim evidence excerpt supplied for field: {key}")
                    if not claim_has_context_support(claim, " ".join(quotes_for_claim)):
                        raise ValueError(
                            f"Evidence excerpt does not adequately support every claim in field: {key}"
                        )
                    rebuilt.extend(quotes_for_claim)
            evidence[key] = list(dict.fromkeys(rebuilt))
            continue
    return analysis


def parse_json_response(answer):
    if not answer:
        raise ValueError("Ollama returned an empty response.")

    candidate = answer.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`").strip()
        if candidate.lower().startswith("json"):
            candidate = candidate[4:].strip()
    try:
        result = json.loads(candidate)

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
- Extract only facts explicitly supported by the excerpts. Every factual clause must be supported by the supplied passages.
- Keep every string field to a maximum of 2 sentences.
- Keep array items short and factual.
- Do not repeat information.
- Do not write lengthy explanations.
- If information is unavailable, write "{MISSING}".
- Evidence is required for every populated field. Evidence entries must be copied verbatim from PAPER EXCERPTS. The application may replace weak or paraphrased evidence entries with matching verbatim source sentences, but it will reject unsupported claim terms and numbers.
- For a populated title, copy the complete title exactly as it appears in PAPER EXCERPTS into evidence.title. The excerpt must come directly from the retrieved PDF context above; never reconstruct or paraphrase it. If no title is present in that context, set analysis.title to "{MISSING}" and evidence.title to [].
- For array fields, provide evidence excerpts that support the listed items.
- Evidence excerpts must be copied exactly; do not paraphrase them.
- Do not use bibliography entries or author biographies as evidence. Do not describe baselines as the proposed method.
- Return the required object with both "analysis" and "evidence" keys.
"""

    required_fields = output_schema["properties"]["analysis"]["required"]

    if len(required_fields) <= 2:
        max_tokens = 900
    else:
        max_tokens = 1500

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

            return validate_grounded_result(result, context, output_schema)

        except (ValueError, requests.Timeout) as error:

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Extraction failed after {MAX_RETRIES} attempts: "
                    f"{error}"
                ) from error

            print(
                f"Invalid response on attempt {attempt}. Retrying..."
            )
            prompt += (
                "\n\nThe previous response failed validation: "
                f"{error}. Correct the analysis values to remove unsupported claims "
                "or numbers. Keep each value concise and use the exact missing-information "
                f"phrase ({MISSING}) when the passages do not support a value. Evidence "
                "must be exact text copied from the supplied passages."
            )
            if "title" in required_fields and "title" in str(error).lower():
                prompt += (
                    " The title field requires evidence.title to be a non-empty "
                    "array containing the complete title copied verbatim from "
                    "PAPER EXCERPTS. Evidence must come directly from the "
                    "retrieved PDF context; do not invent or paraphrase it. "
                    "If the title cannot be found there, set analysis.title to "
                    f'"{MISSING}" and evidence.title to [].'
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

        cleaned = list(dict.fromkeys(
            str(item).strip()
            for item in value
            if str(item).strip()
        ))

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

    stages = [
        (
            "title and research objectives",
            "title and research objectives",
            ["title", "research_objective", "problem_statement"],
            "Extract the exact paper title, the authors' objective, and the problem or gap motivating this study. Distinguish prior-work shortcomings from limitations of the proposed method."
        ),
        (
            "methodology and architecture",
            "methodology and architecture",
            ["methodology", "algorithms_and_technologies"],
            "Describe only the method proposed in this paper: architecture, named backbone, components and roles, data flow, pretraining stages and losses, and fine-tuning. Include model names and mechanisms explicitly given in the passages. Exclude comparison baselines and unrelated cited approaches."
        ),
        (
            "pretraining datasets",
            "pretraining datasets",
            ["dataset"],
            "Extract dataset names and counts stated in passages about the proposed method or experimental settings. Identify only datasets used to pretrain the proposed model. Preserve names, total or per-dataset counts, population, modalities, and pretraining purpose. Exclude downstream evaluation sets and datasets mentioned only in related work. Use the missing-information phrase only if no passage explicitly connects a dataset to pretraining."
        ),
        (
            "evaluation datasets",
            "evaluation datasets",
            ["dataset"],
            "Extract dataset names, counts, and tasks explicitly stated in experimental settings passages. Identify only datasets actually used to fine-tune or evaluate the proposed method. Preserve names, tasks, counts or splits, and modalities. Exclude pretraining-only sets and datasets mentioned only in related work. Use the missing-information phrase only if no passage explicitly connects a dataset to evaluation or fine-tuning."
        ),
        (
            "experimental findings",
            "experimental findings",
            ["key_findings"],
            "Extract quantitative findings from the authors' experiments. Attach each number to its correct task and metric; preserve task-specific parameter reductions exactly. Do not mix results from different tasks."
        ),
        (
            "contributions",
            "contributions",
            ["contributions"],
            "List only novel contributions explicitly claimed for this paper's own method. Exclude comparisons, baseline findings, cited-paper contributions, and general background."
        ),
        (
            "limitations, future scope and conclusion",
            "limitations, future scope and conclusion",
            ["limitations", "future_scope", "conclusion"],
            "Extract limitations and future work only when explicitly stated by the authors for this study. Never infer them. Do not treat references, biographies, completed experiments, or general possibilities as future work. Use the exact missing-information phrase when absent. Summarize the conclusion from the conclusion passage."
        )
    ]

    analysis = dict(SCHEMA)
    dataset_parts = []
    for stage_name, context_key, field_names, task in stages:
        context = get_stage_context(contexts, context_key)
        fields = {
            key: ("array" if isinstance(SCHEMA[key], list) else "string")
            for key in field_names
        }
        if field_names == ["dataset"]:
            role = "pretraining" if stage_name == "pretraining datasets" else "evaluation"
            statements = extract_dataset_statements(context, role)
            if statements:
                dataset_parts.append(
                    f"{role.title()}: " + " ".join(statements)
                )
                continue
        result = extract_stage(client, stage_name, task, context, fields)
        if field_names == ["dataset"]:
            dataset_parts.append(result["dataset"])
        elif field_names == ["key_findings"]:
            evidence_findings = extract_quantitative_findings(context)
            analysis["key_findings"] = evidence_findings or result["key_findings"]
        else:
            analysis.update(result)

    dataset_parts = [part for part in dataset_parts if part != MISSING]
    analysis["dataset"] = " ".join(dataset_parts) if dataset_parts else MISSING

    method_context = get_stage_context(contexts, "methodology and architecture")
    method_evidence = extract_method_statements(method_context)
    if method_evidence:
        analysis["methodology"] = " ".join(
            [analysis["methodology"]] + [
                sentence for sentence in method_evidence
                if normalize_for_match(sentence) not in normalize_for_match(analysis["methodology"])
            ]
        )
    method_components = extract_method_components(method_context)
    analysis["algorithms_and_technologies"] = list(dict.fromkeys(
        analysis["algorithms_and_technologies"] + method_components
    ))

    contribution_context = get_stage_context(contexts, "contributions")
    contribution_statements = extract_contribution_statements(contribution_context)
    if contribution_statements:
        analysis["contributions"] = contribution_statements

    scope_context = get_stage_context(
        contexts,
        "limitations, future scope and conclusion"
    )
    scope_statements = extract_future_statements(scope_context)
    analysis["future_scope"] = scope_statements or [MISSING]

    analysis = validate_final_analysis(analysis, contexts)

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
