"""Stage 3: choose which extracted images are useful for the video.

All candidate images are tiled into labelled contact sheets so the VLM
can review them cheaply in one request, together with the full document
text and the text-understanding knowledge base.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from core.config import stage_settings
from providers.vlm.gemini import GeminiProvider
from utils.json_utils import read_json, write_json
from utils.paths import resolve_path, to_relative

logger = logging.getLogger(__name__)

LABEL_HEIGHT = 45


def collect_candidate_images(document: dict, base_dir: Path) -> list[dict]:
    """Images worth reviewing: existing, non-duplicate, non-tiny."""

    candidates = []

    for page in document["pages"]:
        for image in page.get("images", []):
            if image.get("is_duplicate") or image.get("is_tiny"):
                continue

            path = resolve_path(image["path"], base_dir)
            if not path.exists():
                logger.warning("Image file missing: %s", path)
                continue

            candidates.append({
                "image_id": image["image_id"],
                "page": image["page"],
                "path": path,
            })

    return candidates


def create_contact_sheet(
    extraction_json: str,
    output_dir: str,
    columns: int | None = None,
    thumbnail_size: tuple[int, int] | None = None,
    images_per_sheet: int | None = None,
) -> dict:
    """Create one or more labelled contact sheets of candidate images.

    Writes contact_sheet_<n>.jpg files and image_mapping.json.
    """

    settings = stage_settings("image_selection")
    columns = columns or settings.get("contact_sheet_columns", 4)
    thumbnail_size = thumbnail_size or (
        settings.get("thumbnail_width", 320),
        settings.get("thumbnail_height", 240),
    )
    images_per_sheet = images_per_sheet or settings.get("images_per_contact_sheet", 20)

    extraction_path = Path(extraction_json)
    base_dir = extraction_path.parent
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    document = read_json(extraction_path)
    images = collect_candidate_images(document, base_dir)

    if not images:
        raise ValueError("No usable extracted images found.")

    font = _load_font(16)
    thumb_w, thumb_h = thumbnail_size
    cell_w, cell_h = thumb_w, thumb_h + LABEL_HEIGHT

    mapping = []
    sheet_paths = []

    for sheet_index in range(0, len(images), images_per_sheet):
        chunk = images[sheet_index:sheet_index + images_per_sheet]
        rows = (len(chunk) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "white")
        draw = ImageDraw.Draw(sheet)

        for position, item in enumerate(chunk):
            with Image.open(item["path"]) as original:
                thumbnail = original.convert("RGB")
                thumbnail.thumbnail(thumbnail_size)

            x = (position % columns) * cell_w
            y = (position // columns) * cell_h

            sheet.paste(
                thumbnail,
                (x + (cell_w - thumbnail.width) // 2,
                 y + (thumb_h - thumbnail.height) // 2),
            )
            draw.rectangle([x, y, x + cell_w - 1, y + cell_h - 1], outline="#bbbbbb")
            draw.text(
                (x + 8, y + thumb_h + 8),
                f"{item['image_id']} | Page {item['page']}",
                fill="black",
                font=font,
            )

            mapping.append({
                "index": len(mapping) + 1,
                "image_id": item["image_id"],
                "page": item["page"],
                "original_path": to_relative(item["path"], output_dir),
                "contact_sheet": len(sheet_paths) + 1,
            })

        sheet_path = output_dir / f"contact_sheet_{len(sheet_paths) + 1}.jpg"
        sheet.save(sheet_path, quality=90)
        sheet_paths.append(sheet_path)

    mapping_path = write_json(output_dir / "image_mapping.json", mapping)

    logger.info(
        "Contact sheets: %s (images=%s) mapping=%s",
        len(sheet_paths), len(images), mapping_path,
    )

    return {
        "contact_sheets": [str(path) for path in sheet_paths],
        "mapping": str(mapping_path),
        "total_images": len(images),
    }


SELECTION_PROMPT = """
You are selecting images from a vehicle technical circular for a
mechanic training video. The video must show the mechanic what is
wrong with the vehicle, how to inspect/diagnose it, and how to fix it,
using only information from the circular.

TECHNICAL KNOWLEDGE BASE (from the circular's text):
{knowledge}

FULL DOCUMENT TEXT BY PAGE:
{page_text}

The attached contact sheet(s) show every candidate image. Each
thumbnail is labelled "<image_id> | Page <n>".

Candidate image IDs: {candidate_ids}

Your task:
1. Select every image that helps explain a technical condition,
   inspection, decision or corrective action in the circular
   (component photographs, inspection examples, diagrams, examples
   of normal vs abnormal conditions, debris/contamination examples).
2. Exclude logos, decorative images, headers/footers and images with
   no technical content.
3. Only exclude near-duplicates if they truly add nothing; different
   views of a documented condition are usually worth keeping.
4. Use the page text to understand what each image shows - images
   usually illustrate the text on the same page.
5. Classify EVERY candidate image as either selected or excluded.

Return ONLY valid JSON:

{{
  "selected_images": [
    {{
      "image_id": "exact id",
      "reason": "why it is useful",
      "related_topic": "condition / inspection / action it illustrates"
    }}
  ],
  "excluded_images": [
    {{"image_id": "exact id", "reason": "why it is excluded"}}
  ]
}}

Use only the candidate image IDs listed above. Do not invent IDs.
"""


def select_relevant_images(
    contact_sheet_path: str | list[str],
    mapping_path: str,
    document_analysis: str,
    output_dir: str,
    page_text: str = "",
    provider: GeminiProvider | None = None,
) -> dict:
    """Ask the VLM which images are relevant.

    document_analysis: the text-understanding knowledge base (JSON
    string) or plain document text. No truncation is applied.
    Writes image_selection.json.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sheets = (
        [contact_sheet_path] if isinstance(contact_sheet_path, (str, Path))
        else list(contact_sheet_path)
    )

    mapping = read_json(mapping_path)
    mapping_by_id = {item["image_id"]: item for item in mapping}
    valid_ids = list(mapping_by_id)

    prompt = SELECTION_PROMPT.format(
        knowledge=document_analysis,
        page_text=page_text or "(see knowledge base above)",
        candidate_ids=", ".join(valid_ids),
    )

    settings = stage_settings("image_selection")
    gemini = provider or GeminiProvider()

    logger.info("Image selection: reviewing %s images...", len(valid_ids))

    selection = gemini.generate_json(
        prompt,
        image_paths=sheets,
        max_output_tokens=settings.get("max_output_tokens", 8192),
        raw_output_path=output_dir / "image_selection_raw.txt",
    )

    selected = []
    seen = set()
    for item in selection.get("selected_images", []):
        image_id = item.get("image_id")
        if image_id not in mapping_by_id:
            logger.warning("Ignoring unknown image id from model: %s", image_id)
            continue
        if image_id in seen:
            continue
        seen.add(image_id)
        original = mapping_by_id[image_id]
        selected.append({
            "image_id": image_id,
            "reason": item.get("reason", ""),
            "related_topic": item.get("related_topic", ""),
            "page": original["page"],
            "original_path": original["original_path"],
        })

    excluded = [
        item for item in selection.get("excluded_images", [])
        if item.get("image_id") in mapping_by_id
        and item.get("image_id") not in seen
    ]
    classified = seen | {item["image_id"] for item in excluded}
    for image_id in valid_ids:
        if image_id not in classified:
            logger.warning("Model did not classify %s; marking excluded.", image_id)
            excluded.append({
                "image_id": image_id,
                "reason": "Not classified by the model.",
            })

    if not selected:
        raise ValueError("The model did not select any valid images.")

    selected.sort(key=lambda item: valid_ids.index(item["image_id"]))

    result = {"selected_images": selected, "excluded_images": excluded}
    output_path = write_json(output_dir / "image_selection.json", result)

    logger.info(
        "Image selection done: %s of %s selected -> %s",
        len(selected), len(valid_ids), output_path,
    )

    return result


def run_image_selection(
    extraction_json: str,
    text_understanding_json: str | None,
    output_dir: str,
    provider: GeminiProvider | None = None,
) -> dict:
    """Contact sheets + VLM selection in one call."""

    sheets = create_contact_sheet(extraction_json, output_dir)
    document = read_json(extraction_json)

    page_text = "\n\n".join(
        f"PAGE {page['page_number']}:\n{page.get('text', '')}"
        for page in document["pages"]
    )

    if text_understanding_json and Path(text_understanding_json).exists():
        knowledge = json.dumps(
            read_json(text_understanding_json), ensure_ascii=False
        )
    else:
        knowledge = "(not available)"

    return select_relevant_images(
        contact_sheet_path=sheets["contact_sheets"],
        mapping_path=sheets["mapping"],
        document_analysis=knowledge,
        output_dir=output_dir,
        page_text=page_text,
        provider=provider,
    )


def _load_font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()
