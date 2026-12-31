"""Manual check: storyboard from the test text + image understanding outputs.

Run from the project root: python -m tests.test_storyboard
"""

from stages.storyboard import create_storyboard


def main():
    storyboard = create_storyboard(
        text_understanding_json="output/test_text_understanding/text_understanding.json",
        image_understanding_json="output/test_image_understanding/image_understanding.json",
        output_dir="output/test_storyboard",
    )

    print(f"\n{storyboard.get('video_title')}")
    print(f"{len(storyboard['scenes'])} scenes, {storyboard['total_duration_seconds']} s")
    for scene in storyboard["scenes"]:
        print(f"{scene['scene_number']:>2}. [{scene.get('section')}] {scene.get('title')} "
              f"({scene['duration_seconds']}s, {scene.get('visual_type')}, "
              f"images={scene.get('source_image_ids')})")


if __name__ == "__main__":
    main()
