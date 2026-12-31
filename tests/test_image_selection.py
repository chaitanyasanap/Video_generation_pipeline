
from stages.image_selection import create_contact_sheet


def main():
    result = create_contact_sheet(
        extraction_json=(
            "output/test_preprocessing/"
            "document_extraction.json"
        ),
        output_dir="output/test_image_selection",
        columns=4,
    )

    print("\nContact sheet summary:")
    print(result)


if __name__ == "__main__":
    main()
