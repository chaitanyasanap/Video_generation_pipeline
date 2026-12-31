"""Manual check: run text understanding on the sample extraction.

Run from the project root: python -m tests.test_text_understanding
"""

from stages.text_understanding import understand_text


def main():
    result = understand_text(
        extraction_json="output/test_preprocessing/document_extraction.json",
        output_dir="output/test_text_understanding",
    )

    identity = result["document_identity"]
    print("\n--- TEXT UNDERSTANDING SUMMARY ---")
    print("Bulletin:", identity.get("bulletin_number"), "-", identity.get("title"))
    print("Purpose:", result["document_purpose"])

    for key in (
        "technical_conditions",
        "diagnostic_procedures",
        "decision_rules",
        "corrective_actions",
        "warnings_and_precautions",
    ):
        print(f"{key}: {len(result[key])}")

    print("\nConditions:")
    for condition in result["technical_conditions"]:
        print(f"- {condition.get('condition_id')}: {condition.get('component')} "
              f"-> {condition.get('observed_condition')}")


if __name__ == "__main__":
    main()
