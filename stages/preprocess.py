"""Stage 1: extract text, tables and images from a PDF circular."""

from __future__ import annotations

import hashlib
import io
import logging
import re
from pathlib import Path

import pdfplumber
from PIL import Image
from pypdf import PdfReader

from utils.json_utils import write_json
from utils.paths import to_relative

logger = logging.getLogger(__name__)

# Formats Gemini accepts directly.
_SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def preprocess_pdf(pdf_path: str, output_dir: str) -> dict:
    """Extract text, tables and images from a PDF.

    Writes <output_dir>/document_extraction.json and
    <output_dir>/images/*. Image paths in the JSON are relative to
    output_dir.
    """

    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    pages = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            tables = page.extract_tables() or []

            # Where images are placed on the page (PDF points).
            placements = [
                {
                    "x0": _round(image.get("x0")),
                    "top": _round(image.get("top")),
                    "x1": _round(image.get("x1")),
                    "bottom": _round(image.get("bottom")),
                    "width": _round(image.get("width")),
                    "height": _round(image.get("height")),
                }
                for image in (page.images or [])
            ]

            pages.append({
                "page_number": page_number,
                "text": text,
                "tables": tables,
                "image_placements": placements,
                "images": [],
            })

    extracted_images = extract_pdf_images(
        pdf_path=str(pdf_path),
        output_dir=str(output_dir),
    )

    images_by_page: dict[int, list] = {}
    for image in extracted_images:
        images_by_page.setdefault(image["page"], []).append(image)

    for page in pages:
        page["images"] = images_by_page.get(page["page_number"], [])

    usable = [
        image for image in extracted_images
        if not image["is_duplicate"] and not image["is_tiny"]
    ]

    result = {
        "source_pdf": pdf_path.name,
        "total_pages": len(pages),
        "total_images": len(extracted_images),
        "usable_images": len(usable),
        "pages": pages,
    }

    json_path = write_json(output_dir / "document_extraction.json", result)

    logger.info(
        "PDF processed: %s | pages=%s images=%s usable=%s | %s",
        pdf_path.name, len(pages), len(extracted_images), len(usable), json_path,
    )

    return result


def extract_pdf_images(
    pdf_path: str,
    output_dir: str,
    min_side_px: int = 40,
) -> list:
    """Extract embedded images from a PDF using pypdf.

    Images in formats Gemini cannot read (JPEG2000, TIFF, CMYK, ...)
    are converted to PNG. Duplicate images (same pixels, e.g. a logo
    repeated on every page) and tiny images are flagged.
    """

    pdf_path = Path(pdf_path)
    base_dir = Path(output_dir)
    images_dir = base_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    reader = PdfReader(str(pdf_path))
    extracted = []
    seen_hashes: dict[str, str] = {}

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            images = page.images
        except Exception as error:  # pypdf can fail on odd encodings
            logger.warning("Could not read images on page %s: %s", page_number, error)
            continue

        for image_index, image in enumerate(images, start=1):
            image_id = f"page_{page_number}_image_{image_index}"

            try:
                data = image.data
            except Exception as error:
                logger.warning("Could not decode %s: %s", image_id, error)
                continue

            safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", image.name or "img")
            image_path, width, height = _save_image(
                data, images_dir / f"{image_id}_{safe_name}"
            )

            if image_path is None:
                logger.warning("Skipping unreadable image %s", image_id)
                continue

            digest = hashlib.sha1(image_path.read_bytes()).hexdigest()
            duplicate_of = seen_hashes.get(digest)
            if duplicate_of is None:
                seen_hashes[digest] = image_id

            extracted.append({
                "image_id": image_id,
                "page": page_number,
                "path": to_relative(image_path, base_dir),
                "filename": image_path.name,
                "width_px": width,
                "height_px": height,
                "is_tiny": min(width, height) < min_side_px,
                "is_duplicate": duplicate_of is not None,
                "duplicate_of": duplicate_of,
            })

    logger.info("Images extracted: %s -> %s", len(extracted), images_dir)
    return extracted


def _save_image(data: bytes, target: Path) -> tuple[Path | None, int, int]:
    """Save image bytes, converting to PNG when needed."""

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            width, height = img.size
            suffix = target.suffix.lower()
            needs_convert = (
                suffix not in _SUPPORTED_SUFFIXES
                or img.mode not in ("RGB", "L", "RGBA", "LA", "P")
            )

            if not needs_convert:
                target.write_bytes(data)
                return target, width, height

            converted = img.convert("RGBA" if "A" in img.mode else "RGB")
            png_path = target.with_suffix(".png")
            converted.save(png_path, format="PNG")
            return png_path, width, height
    except Exception as error:
        logger.debug("PIL could not open %s: %s", target.name, error)
        return None, 0, 0


def _round(value):
    return round(value, 2) if isinstance(value, (int, float)) else value
