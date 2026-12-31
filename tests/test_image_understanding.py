"""Manual check: image understanding on the selected images.

Run from the project root: python -m tests.test_image_understanding
"""

from stages.image_understanding import understand_selected_images


def main():
    result = understand_selected_images(
        extraction_json="output/test_preprocessing/document_extraction.json",
        selection_json="output/test_image_selection/image_selection.json",
        output_dir="output/test_image_understanding",
        text_understanding_json="output/test_text_understanding/text_understanding.json",
    )

    print("\n--- IMAGE UNDERSTANDING RESULTS ---")
    for image in result["image_analyses"]:
        print(f"\nImage: {image['image_id']} (page {image['page']})")
        print(f"Component: {image.get('component')}")
        print(f"State: {image.get('depicted_state')}")
        for observation in image.get("visual_observations", []):
            print(f"- {observation}")


if __name__ == "__main__":
    main()
