
import re
from dataclasses import dataclass
from io import BytesIO

import pymupdf as fitz
import pytesseract
from PIL import Image


# If Tesseract is not in PATH, enter its installation path here.
TESSERACT_PATH = None
# Example:
# TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

OCR_SCALE = 2
MIN_TEXT_LENGTH_FOR_OCR = 30


@dataclass
class PageBlock:
    text: str
    page_num: int
    is_heading: bool = False


RESEARCH_HEADINGS = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "literature review",
    "problem statement",
    "research objectives",
    "objectives",
    "methodology",
    "materials and methods",
    "proposed method",
    "proposed approach",
    "proposed framework",
    "proposed system",
    "research questions",
    "model architecture",
    "network architecture",
    "experiments",
    "experimental setup",
    "experimental results",
    "results",
    "discussion",
    "ablation study",
    "dataset",
    "datasets",
    "evaluation",
    "evaluation metrics",
    "implementation details",
    "data collection",
    "data analysis",
    "conclusion",
    "conclusions",
    "limitations",
    "future work",
    "future directions",
    "acknowledgment",
    "acknowledgement",
    "acknowledgements",
    "acknowledgments",
    "references",
    "bibliography",
}


def normalize_text(text):
    text = text.replace("\x00", " ")
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)

    return text.strip()


def normalize_heading(text):
    text = normalize_text(text)
    text = re.sub(r"\s+", " ", text)

    return text.strip(" .:;-")


def detect_heading(text):
    text = normalize_heading(text)

    if not text or len(text) > 150:
        return False

    words = text.split()

    if len(words) > 18:
        return False

    normalized = text.lower()

    # Exact known academic headings.
    if normalized in RESEARCH_HEADINGS:
        return True

    # Roman numeral headings:
    # III. PROPOSED METHOD
    # IV. EXPERIMENTS
    if re.match(
        r"^[IVXLCDM]+\s*[\.\)]\s+[A-Z]",
        text
    ):
        return True

    # Numbered headings:
    # 1. Introduction
    # 1.1 Dataset
    # 2) Experimental Setup
    # 3.2 Evaluation Metrics
    if re.match(
        r"^\d+(?:\.\d+)*\s*[\.\)]\s+[A-Z]",
        text
    ):
        return True

    # Lettered subsections:
    # A. Notations
    # B. Model Architecture
    if re.match(
        r"^[A-Z]\s*[\.\)]\s+[A-Z]",
        text
    ):
        return True

    # Short uppercase headings are common, but table and figure captions
    # often use uppercase too. Numbered captions should remain body content.
    if (
        text.isupper()
        and 1 < len(words) <= 5
        and len(text) <= 40
        and not re.match(r"^(?:TABLE|FIG(?:URE)?)(?:\s|\.|$)", text)
    ):
        return True

    # Common title-case headings without numbering.
    if normalized in {
        "proposed framework",
        "proposed system",
        "experimental setup",
        "evaluation metrics",
        "implementation details",
        "downstream tasks",
        "data preprocessing",
        "data collection",
        "data analysis",
    }:
        return True

    return False


def extract_with_ocr(page):
    pix = page.get_pixmap(
        matrix=fitz.Matrix(OCR_SCALE, OCR_SCALE),
        alpha=False
    )

    image = Image.open(BytesIO(pix.tobytes("png")))

    if TESSERACT_PATH:
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

    return pytesseract.image_to_string(
        image,
        config="--psm 3"
    )


def extract_page_text(page):
    page_blocks = page.get_text("blocks", sort=False)

    width = page.rect.width
    ordinary = [b for b in page_blocks if len(b) > 4 and str(b[4]).strip()]
    left = [b for b in ordinary if (b[0] + b[2]) / 2 < width * .46]
    right = [b for b in ordinary if (b[0] + b[2]) / 2 > width * .54]
    centers = [(b[0] + b[2]) / 2 for b in ordinary]
    two_columns = any(x < width * .42 for x in centers) and any(x > width * .58 for x in centers)
    if two_columns:
        narrow_left = [b for b in left if b[2] - b[0] < width * .55]
        narrow_right = [b for b in right if b[2] - b[0] < width * .55]
        column_pairs = [
            (min(a[1], b[1]), max(a[1], b[1]))
            for a in narrow_left
            for b in narrow_right
            if abs(a[1] - b[1]) <= 100
        ]

        if column_pairs:
            column_start = min(pair[0] for pair in column_pairs)
            top = [b for b in ordinary if b[1] < column_start]
            body = [b for b in ordinary if b[1] >= column_start]
            body_left = [b for b in body if (b[0] + b[2]) / 2 < width / 2
                         and b[2] - b[0] < width * .65]
            body_right = [b for b in body if (b[0] + b[2]) / 2 >= width / 2
                          and b[2] - b[0] < width * .65]
            body_spanning = [b for b in body
                             if b[2] - b[0] >= width * .65]
            page_blocks = (
                sorted(top, key=lambda b: (b[1], b[0]))
                + sorted(body_left, key=lambda b: (b[1], b[0]))
                + sorted(body_right, key=lambda b: (b[1], b[0]))
                + sorted(body_spanning, key=lambda b: (b[1], b[0]))
            )
        else:
            page_blocks = (
                sorted([b for b in ordinary if b[2] - b[0] >= width * .65],
                       key=lambda b: (b[1], b[0]))
                + sorted(narrow_left, key=lambda b: (b[1], b[0]))
                + sorted(narrow_right, key=lambda b: (b[1], b[0]))
            )
    else:
        page_blocks = sorted(ordinary, key=lambda b: (b[1], b[0]))

    text_parts = []

    for block in page_blocks:
        if len(block) <= 4:
            continue

        block_text = normalize_text(block[4])

        if block_text:
            # Keep PDF text blocks intact. Splitting every line here destroys
            # paragraph context and makes section-aware chunking ineffective.
            text_parts.append(block_text)

    page_text = "\n\n".join(text_parts)

    # OCR fallback for scanned or nearly empty pages.
    if len(page_text.strip()) < MIN_TEXT_LENGTH_FOR_OCR:
        try:
            ocr_text = extract_with_ocr(page)

            if len(ocr_text.strip()) > len(page_text.strip()):
                page_text = ocr_text

        except Exception as error:
            print(
                f"OCR warning on page {page.number + 1}: {error}"
            )

    return page_text


def extract_pages(pdf_path):
    blocks = []

    try:
        doc = fitz.open(pdf_path)

    except Exception as error:
        raise ValueError(
            f"Unable to open PDF file: {error}"
        ) from error

    try:
        if doc.is_encrypted:
            raise ValueError(
                "The PDF is password-protected and cannot be extracted."
            )

        for page_index, page in enumerate(doc):
            page_number = page_index + 1

            page_text = extract_page_text(page)

            if not page_text.strip():
                print(
                    f"Warning: No text extracted from page {page_number}."
                )
                continue

            paragraphs = re.split(r"\n\s*\n", page_text)

            for paragraph in paragraphs:
                paragraph = normalize_text(paragraph)

                if not paragraph:
                    continue

                current_lines = []

                def flush_lines():
                    text = normalize_text("\n".join(current_lines))
                    if text:
                        blocks.append(PageBlock(
                            text=text,
                            page_num=page_number,
                            is_heading=False
                        ))
                    current_lines.clear()

                for line in paragraph.splitlines():
                    line = normalize_text(line)
                    if detect_heading(line):
                        flush_lines()
                        blocks.append(PageBlock(
                            text=line,
                            page_num=page_number,
                            is_heading=True
                        ))
                    elif line:
                        current_lines.append(line)

                flush_lines()

    finally:
        doc.close()

    pages_extracted = len({
        block.page_num for block in blocks
    })

    heading_count = sum(
        1 for block in blocks if block.is_heading
    )

    print(
        f"Extracted text from {pages_extracted} pages."
    )
    print(
        f"Total text blocks: {len(blocks)}"
    )
    print(
        f"Detected headings: {heading_count}"
    )

    if not blocks:
        raise ValueError(
            "No text could be extracted from the PDF. "
            "Check the PDF or install Tesseract OCR for scanned documents."
        )

    return blocks
