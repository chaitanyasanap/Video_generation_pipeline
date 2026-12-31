
from stages.understand import understand_document


def main():
    understand_document(
        extraction_json=(
            "output/test_preprocessing/"
            "document_extraction.json"
        ),
        output_dir="output/test_understanding",
    )


if __name__ == "__main__":
    main()
