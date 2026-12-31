
from stages.preprocess import preprocess_pdf


def main():
    result = preprocess_pdf(
        pdf_path="data/sample/test_circular.pdf",
        output_dir="output/test_preprocessing",
    )

    print("\n--- EXTRACTION SUMMARY ---")
    print("Pages:", result["total_pages"])
    print("Images:", result["total_images"])

    for page in result["pages"]:
        print(f"\nPage {page['page_number']}")
        print("Text preview:", page["text"][:300])
        print("Tables found:", len(page["tables"]))
        print("Images found:", len(page["images"]))


if __name__ == "__main__":
    main()
