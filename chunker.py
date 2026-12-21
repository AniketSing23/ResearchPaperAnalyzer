
import re
from dataclasses import dataclass

MAX_CHARS = 2200
OVERLAP = 250


@dataclass
class Chunk:
    chunk_id: int
    heading: str
    text: str
    page_start: int
    page_end: int
    is_research_section: bool
    boost_score: float


RESEARCH_KEYWORDS = [
    "abstract",
    "introduction",
    "objective",
    "problem statement",
    "related work",
    "literature review",
    "methodology",
    "proposed method",
    "proposed approach",
    "model architecture",
    "network architecture",
    "pretraining",
    "self-supervised",
    "training strategy",
    "dataset",
    "data description",
    "experimental setup",
    "implementation details",
    "experiments",
    "results",
    "quantitative results",
    "discussion",
    "ablation",
    "contributions",
    "limitations",
    "future work",
    "future directions",
    "conclusion",
]

EXCLUDED_HEADINGS = [
    "references",
    "bibliography",
    "acknowledgment",
    "acknowledgement",
    "author biography",
    "author biographies",
    "biography",
    "biographies",
    "about the authors",
]

SECTION_WEIGHTS = {
    "abstract": 2.0,
    "proposed method": 2.5,
    "proposed approach": 2.5,
    "methodology": 2.3,
    "architecture": 2.5,
    "pretraining": 2.3,
    "dataset": 2.3,
    "experimental setup": 2.2,
    "experiments": 2.2,
    "results": 2.5,
    "contributions": 2.0,
    "limitations": 1.8,
    "future work": 1.8,
    "conclusion": 1.8,
    "discussion": 1.5,
    "introduction": 1.2,
    "related work": 0.9,
    "background": 0.8,
}


def normalize_heading(heading):
    heading = re.sub(r"\s+", " ", heading)
    return heading.strip(" .:-")


def is_excluded_heading(heading):
    heading_lower = normalize_heading(heading).lower()

    return any(
        keyword in heading_lower
        for keyword in EXCLUDED_HEADINGS
    )


def is_research_heading(heading):
    heading_lower = normalize_heading(heading).lower()

    return any(
        keyword in heading_lower
        for keyword in RESEARCH_KEYWORDS
    )


def looks_like_section_heading(text):
    """
    Detect common numbered academic section headings when the
    PDF extractor has not already identified them as headings.
    """

    text = normalize_heading(text)

    if len(text) > 110:
        return False

    patterns = [
        r"^(?:\d+|[IVX]+)\s*[\.\)]\s+[A-Z]",
        r"^(?:\d+\.)+\s+[A-Z]",
    ]

    if any(re.match(pattern, text) for pattern in patterns):
        return True

    return (
        text.isupper()
        and len(text) <= 40
        and 1 < len(text.split()) <= 5
        and not re.match(r"^(?:TABLE|FIG(?:URE)?)(?:\s|\.|$)", text)
    )


def calculate_boost(heading):
    heading_lower = normalize_heading(heading).lower()

    for keyword, weight in SECTION_WEIGHTS.items():
        if keyword in heading_lower:
            return weight

    if is_research_heading(heading):
        return 1.2

    return 1.0


def split_text(text):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text).strip()

    if not text:
        return []

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    pieces = []
    current = ""

    for paragraph in paragraphs:

        if len(paragraph) > MAX_CHARS:

            if current:
                pieces.append(current)
                current = ""

            start = 0

            while start < len(paragraph):
                end = min(start + MAX_CHARS, len(paragraph))

                if end < len(paragraph):
                    boundary = paragraph.rfind(" ", start, end)

                    if boundary > start:
                        end = boundary

                piece = paragraph[start:end].strip()

                if piece:
                    pieces.append(piece)

                if end >= len(paragraph):
                    break

                start = max(end - OVERLAP, start + 1)

        elif not current:
            current = paragraph

        elif len(current) + len(paragraph) + 2 <= MAX_CHARS:
            current += "\n\n" + paragraph

        else:
            pieces.append(current)
            current = paragraph

    if current:
        pieces.append(current)

    return pieces


def build_chunks(blocks):
    chunks = []

    current_heading = "General Section"
    buffer = []
    buffer_chars = 0

    page_start = None
    page_end = None

    skip_section = False
    document_tail_excluded = False

    def flush_buffer():
        nonlocal buffer
        nonlocal buffer_chars
        nonlocal page_start
        nonlocal page_end

        if not buffer:
            return

        if not skip_section:

            combined_text = "\n\n".join(buffer)
            pieces = split_text(combined_text)

            for piece in pieces:

                if not piece.strip():
                    continue

                chunks.append(
                    Chunk(
                        chunk_id=len(chunks),
                        heading=current_heading,
                        text=piece,
                        page_start=page_start,
                        page_end=page_end,
                        is_research_section=is_research_heading(
                            current_heading
                        ),
                        boost_score=calculate_boost(current_heading),
                    )
                )

        buffer = []
        buffer_chars = 0
        page_start = None
        page_end = None

    for block in blocks:

        if document_tail_excluded:
            continue

        text = re.sub(r"\s+", " ", block.text).strip()

        if not text:
            continue

        detected_heading = (
            getattr(block, "is_heading", False)
            or looks_like_section_heading(text)
        )

        if detected_heading:

            flush_buffer()

            current_heading = normalize_heading(text)
            skip_section = is_excluded_heading(current_heading)
            if any(
                keyword in current_heading.lower()
                for keyword in ("references", "bibliography")
            ):
                document_tail_excluded = True

            continue

        if skip_section:
            continue

        if page_start is None:
            page_start = block.page_num

        page_end = block.page_num

        buffer.append(text)
        buffer_chars += len(text)

        if buffer_chars >= MAX_CHARS:
            flush_buffer()

    flush_buffer()

    research_count = sum(
        1 for chunk in chunks if chunk.is_research_section
    )

    print(f"Created {len(chunks)} chunks.")
    print(f"Research-section chunks: {research_count}")
    print(f"Excluded reference/acknowledgement sections.")

    return chunks
