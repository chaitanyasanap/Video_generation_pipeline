"""Stage 4: VLM study of the selected images (full resolution)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from core.config import stage_settings
from providers.vlm.gemini import GeminiProvider
from utils.json_utils import read_json, write_json
from utils.paths import resolve_path

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """
You are an automotive technical document analyst studying images from
a vehicle technical service bulletin. Your analysis will be used to
build a mechanic training video.

TECHNICAL KNOWLEDGE BASE (extracted from the bulletin text):
{knowledge}

IMAGE CONTEXT (one entry per attached image, same order):
{image_context}

Each attached image is preceded by "Image reference: <file name>";
the file name starts with the image ID.

For EACH image, determine:
1. component: what component is visibly shown.
2. visual_observations: visible marks, damage, wear, colour changes,
   debris, labels, arrows or readable text.
3. depicted_state: one of "abnormal - action required",
   "minor wear - component level repair", "normal per document",
   "reference / diagram", "unclear" - based on the bulletin text.
4. technical_significance: what the condition indicates; keep visible
   evidence separate from interpretation.
5. document_context: what the bulletin says about this image/condition.
6. related_condition_ids / related_procedure_ids / related_action_ids:
   IDs from the knowledge base that this image illustrates.
7. document_stated_actions: inspection, measurement or repair actions
   explicitly stated in the bulletin for this condition.
8. key_visual_regions: where in the image the mechanic should look
   (e.g. "upper-left lobe, horizontal scoring lines") - useful for
   on-screen highlights.
9. video_usefulness: how the image helps teach a mechanic.
10. uncertainties: anything that cannot be read or identified.

RULES:
- Do not invent repair procedures, torque values or specifications.
- Do not claim a component must be replaced unless the bulletin says so.
- Do not assume every visible mark is a defect.
- Preserve the exact image IDs and page numbers.

Return ONLY valid JSON:

{{
  "image_analyses": [
    {{
      "image_id": "page_2_image_1",
      "page": 2,
      "component": "",
      "visual_observations": [],
      "depicted_state": "",
      "technical_significance": "",
      "document_context": "",
      "related_condition_ids": [],
      "related_procedure_ids": [],
      "related_action_ids": [],
      "document_stated_actions": [],
      "key_visual_regions": [],
      "video_usefulness": "",
      "uncertainties": []
    }}
  ]
}}
"""


def understand_selected_images(
    extraction_json: str,
    selection_json: str,
    output_dir: str,
    text_understanding_json: str | None = None,
    provider: GeminiProvider | None = None,
) -> dict:
    """Analyse the selected images with their page context.

    Writes <output_dir>/image_understanding.json.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    document = read_json(extraction_json)
    selection = read_json(selection_json)
    selection_dir = Path(selection_json).parent

    selected_images = selection.get("selected_images", [])
    if not selected_images:
        raise ValueError("No selected images to analyse.")

    knowledge = "(not available)"
    if text_understanding_json and Path(text_understanding_json).exists():
        knowledge = json.dumps(read_json(text_understanding_json), ensure_ascii=False)

    pages_by_number = {page["page_number"]: page for page in document["pages"]}
    settings = stage_settings("image_understanding")
    batch_size = max(1, int(settings.get("images_per_request", 8)))

    gemini = provider or GeminiProvider()
    analyses: list[dict] = []

    for start in range(0, len(selected_images), batch_size):
        batch = selected_images[start:start + batch_size]
        batch_number = start // batch_size + 1

        image_paths = []
        image_context = []

        for image in batch:
            path = resolve_path(image["original_path"], selection_dir)
            if not path.exists():
                raise FileNotFoundError(f"Selected image not found: {path}")

            page = pages_by_number.get(image["page"], {})
            image_paths.append(path)
            image_context.append({
                "image_id": image["image_id"],
                "page": image["page"],
                "selection_reason": image.get("reason", ""),
                "page_text": page.get("text", ""),
                "page_tables": page.get("tables", []),
            })

        logger.info(
            "Image understanding batch %s: %s images...",
            batch_number, len(batch),
        )

        prompt = PROMPT_TEMPLATE.format(
            knowledge=knowledge,
            image_context=json.dumps(image_context, indent=2, ensure_ascii=False),
        )

        result = gemini.generate_json(
            prompt,
            image_paths=image_paths,
            max_output_tokens=settings.get("max_output_tokens", 32768),
            raw_output_path=output_dir / f"image_understanding_raw_{batch_number}.txt",
        )

        batch_analyses = _validate_batch(result, batch)
        analyses.extend(batch_analyses)

    # Attach file paths so later stages can find the images.
    by_id = {image["image_id"]: image for image in selected_images}
    for analysis in analyses:
        source = by_id[analysis["image_id"]]
        analysis["page"] = source["page"]
        analysis["image_path"] = str(
            resolve_path(source["original_path"], selection_dir)
        )

    output = {
        "source_pdf": document["source_pdf"],
        "image_analyses": analyses,
    }
    output_path = write_json(output_dir / "image_understanding.json", output)

    logger.info("Image understanding done: %s images -> %s", len(analyses), output_path)
    return output


def _validate_batch(result: dict, batch: list[dict]) -> list[dict]:
    expected = [image["image_id"] for image in batch]
    returned = {
        item.get("image_id"): item
        for item in result.get("image_analyses", [])
        if isinstance(item, dict)
    }

    missing = [image_id for image_id in expected if image_id not in returned]
    unexpected = set(returned) - set(expected)

    if unexpected:
        logger.warning("Ignoring unexpected image IDs: %s", unexpected)

    if missing:
        raise ValueError(
            f"Image understanding did not return analyses for: {missing}"
        )

    return [returned[image_id] for image_id in expected]
