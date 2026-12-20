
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
    "conclusion",
    "conclusions",
    "limitations",
    "future work",
    "future directions",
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
    # B. Medical Transformer Network
    if re.match(
        r"^[A-Z]\s*[\.\)]\s+[A-Z]",
        text
    ):
        return True

    # Uppercase academic section headings.
    if text.isupper() and 1 < len(words) <= 15:
        return True

    # Title-case headings without numbering.
    if normalized in {
        "pretraining medical transformer",
        "experimental setup",
        "brain disease diagnosis",
        "brain age prediction",
        "brain tumor segmentation",
        "evaluation metrics",
        "implementation details",
        "downstream tasks",
        "data preprocessing",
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
    page_blocks = page.get_text("blocks", sort=True)

    text_parts = []

    for block in page_blocks:
        if len(block) <= 4:
            continue

        block_text = normalize_text(block[4])

        if block_text:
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

            paragraphs = re.split(
                r"\n\s*\n",
                page_text
            )

            for paragraph in paragraphs:
                paragraph = normalize_text(paragraph)

                if not paragraph:
                    continue

                lines = [
                    line.strip()
                    for line in paragraph.splitlines()
                    if line.strip()
                ]

                for line in lines:
                    line = normalize_text(line)

                    if not line:
                        continue

                    blocks.append(
                        PageBlock(
                            text=line,
                            page_num=page_number,
                            is_heading=detect_heading(line)
                        )
                    )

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
