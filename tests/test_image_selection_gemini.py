"""Manual check: contact sheets + Gemini image selection.

Run from the project root: python -m tests.test_image_selection_gemini
"""

from stages.image_selection import run_image_selection


def main():
    result = run_image_selection(
        extraction_json="output/test_preprocessing/document_extraction.json",
        text_understanding_json="output/test_text_understanding/text_understanding.json",
        output_dir="output/test_image_selection",
    )

    print("\n--- SELECTED IMAGES ---")
    for image in result["selected_images"]:
        print(f"{image['image_id']} | Page {image['page']} | {image['reason']}")

    print("\n--- EXCLUDED IMAGES ---")
    for image in result["excluded_images"]:
        print(f"{image['image_id']} | {image['reason']}")


if __name__ == "__main__":
    main()
