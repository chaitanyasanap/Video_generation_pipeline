"""Manual check: single-image Gemini call on an extracted circular image.

Run from the project root: python -m tests.test_gemini_image
(run tests.test_preprocess first so the image exists)
"""

from pathlib import Path

from providers.vlm.gemini import GeminiProvider

IMAGE = Path("output/test_preprocessing/images/page_2_image_1_I1.jpg")


def main():
    if not IMAGE.exists():
        raise SystemExit(f"{IMAGE} not found - run python -m tests.test_preprocess first.")

    gemini = GeminiProvider()
    response = gemini.generate_with_image(
        prompt=(
            "Describe what you can see in this image. "
            "Identify visible mechanical components. "
            "Do not guess if something is unclear."
        ),
        image_path=str(IMAGE),
    )

    print("\nGemini image analysis:")
    print(response)


if __name__ == "__main__":
    main()
