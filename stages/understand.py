"""LEGACY prototype (one call per image). Superseded by
text_understanding -> image_selection -> image_understanding -> storyboard.
Kept for reference; run_pipeline.py does not use it.
"""

import json
from pathlib import Path

from providers.vlm.gemini import GeminiProvider
from utils.paths import resolve_path


def understand_document(
    extraction_json: str,
    output_dir: str,
) -> dict:

    extraction_path = Path(extraction_json)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not extraction_path.exists():
        raise FileNotFoundError(
            f"Extraction JSON not found: {extraction_path}"
        )

    document = json.loads(
        extraction_path.read_text(encoding="utf-8")
    )

    gemini = GeminiProvider()

    # 1. Combine the extracted text from all pages.
    document_text = ""

    for page in document["pages"]:
        document_text += (
            f"\n\nPAGE {page['page_number']}\n"
            f"{page['text']}\n"
        )

        for table_index, table in enumerate(page["tables"], start=1):
            document_text += (
                f"\nTABLE {table_index}:\n"
                f"{json.dumps(table, ensure_ascii=False)}\n"
            )

    # 2. Ask Gemini to understand the overall document.
    document_prompt = f"""
You are analysing a vehicle technical circular.

Analyse the following extracted document.

Identify:
- Vehicle or component mentioned
- Purpose of the circular
- Technical problem or issue described
- Important specifications and measurements
- Repair or inspection instructions explicitly stated
- Tools or parts explicitly mentioned
- Missing or unclear information

Do not invent repair procedures or technical specifications.
Distinguish explicit information from uncertainty.
Preserve page references wherever possible.

DOCUMENT:
{document_text}
"""

    print("Analysing document text with Gemini...")

    document_analysis = gemini.generate_text(document_prompt)

    # 3. Analyse each extracted image with its page context.
    image_analyses = []

    for page in document["pages"]:
        page_number = page["page_number"]
        page_text = page["text"]

        for image in page["images"]:

            image_path = resolve_path(image["path"], extraction_path.parent)

            if not image_path.exists():
                print(f"Image missing: {image_path}")
                continue

            print(f"Analysing {image['image_id']}...")

            image_prompt = f"""
You are analysing an image from a vehicle technical circular.

DOCUMENT CONTEXT:
{document_analysis}

TEXT FROM PAGE {page_number}:
{page_text}

IMAGE ID: {image['image_id']}

Analyse only what is visibly supported by the image.

Identify:
- Visible vehicle components
- Labels, markings and readable text
- Diagrams, arrows or annotations
- What the image appears to demonstrate
- Whether it may be useful for a repair instruction video

Do not guess component identities or repair actions.
Mention anything unclear or uncertain.
Keep the original image ID and page number.
"""

            try:
                analysis = gemini.generate_with_image(
                    prompt=image_prompt,
                    image_path=str(image_path),
                )

                image_analyses.append({
                    "image_id": image["image_id"],
                    "page": page_number,
                    "image_path": str(image_path),
                    "analysis": analysis,
                })

            except Exception as error:
                print(
                    f"Failed to analyse {image['image_id']}: {error}"
                )

    # 4. Save all understanding outputs.
    result = {
        "source_pdf": document["source_pdf"],
        "document_analysis": document_analysis,
        "image_analyses": image_analyses,
    }

    output_path = output_dir / "document_understanding.json"

    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nDocument understanding completed.")
    print(f"Images analysed: {len(image_analyses)}")
    print(f"Output saved to: {output_path}")

    return result
