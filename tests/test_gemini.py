
from providers.vlm.gemini import GeminiProvider


def main():
    gemini = GeminiProvider()

    response = gemini.generate_text(
        "Reply with exactly these two words: GEMINI WORKS"
    )

    print("\nGemini response:")
    print(response)


if __name__ == "__main__":
    main()
