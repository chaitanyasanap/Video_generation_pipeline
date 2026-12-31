
from stages.preprocess import extract_pdf_images


def main():
    images = extract_pdf_images(
        pdf_path="data/sample/test_circular.pdf",
        output_dir="output/test_preprocessing",
    )

    print("\n--- IMAGE EXTRACTION SUMMARY ---")

    for image in images:
        print(f"Page: {image['page']}")
        print(f"File: {image['filename']}")
        print(f"Path: {image['path']}")
        print("-" * 30)


if __name__ == "__main__":
    main()
