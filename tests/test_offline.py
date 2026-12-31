"""Offline unit tests (no API calls). Run: python -m pytest tests/test_offline.py"""

from pathlib import Path

import pytest
from PIL import Image

from stages.image_selection import create_contact_sheet
from stages.preprocess import preprocess_pdf
from stages.storyboard import (
    render_storyboard_markdown,
    validate_storyboard,
    write_scene_prompts,
)
from utils.json_utils import parse_model_json, write_json

SAMPLE_PDF = Path(__file__).resolve().parent.parent / "data" / "sample" / "test_circular.pdf"


def test_parse_plain_json():
    assert parse_model_json('{"a": 1}') == {"a": 1}


def test_parse_fenced_json():
    assert parse_model_json('```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}


def test_parse_json_with_prose():
    assert parse_model_json('Here you go:\n{"a": 1}\nThanks') == {"a": 1}


def test_parse_truncated_json_raises():
    with pytest.raises(ValueError):
        parse_model_json('{"a": [1, 2')


def test_contact_sheet_and_mapping(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    pages = []
    for number in range(1, 6):
        path = images_dir / f"page_{number}_image_1.png"
        Image.new("RGB", (200, 150), (number * 40, 80, 120)).save(path)
        pages.append({
            "page_number": number,
            "text": "",
            "tables": [],
            "images": [{
                "image_id": f"page_{number}_image_1",
                "page": number,
                "path": f"images/{path.name}",
                "is_tiny": False,
                "is_duplicate": number == 5,
            }],
        })
    extraction = write_json(tmp_path / "document_extraction.json", {
        "source_pdf": "x.pdf", "pages": pages,
    })

    result = create_contact_sheet(
        str(extraction), str(tmp_path),
        columns=2, thumbnail_size=(100, 80), images_per_sheet=3,
    )

    # Duplicate image excluded; 4 images split over 2 sheets.
    assert result["total_images"] == 4
    assert len(result["contact_sheets"]) == 2
    with Image.open(result["contact_sheets"][0]) as sheet:
        assert sheet.size == (200, 2 * (80 + 45))


def test_validate_storyboard_drops_unknown_images(tmp_path):
    image1 = tmp_path / "page_2_image_1.jpg"
    image2 = tmp_path / "page_2_image_2.jpg"
    Image.new("RGB", (10, 10)).save(image1)
    Image.new("RGB", (10, 10)).save(image2)
    storyboard = {
        "scenes": [
            {
                "visual_type": "source_image_animated",
                "source_image_ids": ["page_2_image_1", "page_2_image_2", "bogus"],
                "duration_seconds": 12,
                "source_pages": [2],
                "section": "problem",
                "video_generation_prompt": "Gloved mechanic hand inspects camshaft journal.",
            },
            {
                "visual_type": "source_image_animated",
                "source_image_ids": ["bogus"],
                "duration_seconds": "6",
                "section": "intro",
                "video_generation_prompt": "Workshop intro shot.",
            },
        ]
    }
    result = validate_storyboard(
        storyboard,
        {"page_2_image_1": image1, "page_2_image_2": image2},
        tmp_path,
        scene_duration_seconds=8,
        max_images_per_scene=1,
    )

    assert result["scenes"][0]["source_image_ids"] == ["page_2_image_1"]
    assert result["scenes"][0]["source_image_paths"] == ["page_2_image_1.jpg"]
    assert result["scenes"][0]["reference_image_path"] == "page_2_image_1.jpg"
    assert result["scenes"][1]["visual_type"] == "generated"
    assert result["scenes"][1]["reference_image_path"] is None
    assert result["total_duration_seconds"] == 16.0
    assert "Scene 1" in render_storyboard_markdown(result)

    prompts_dir = write_scene_prompts(result, tmp_path)
    assert (prompts_dir / "scene_01.txt").read_text(encoding="utf-8").strip() == (
        "Gloved mechanic hand inspects camshaft journal."
    )
    assert (prompts_dir / "scene_02.txt").read_text(encoding="utf-8").strip() == (
        "Workshop intro shot."
    )


@pytest.mark.skipif(not SAMPLE_PDF.exists(), reason="sample PDF not present")
def test_preprocess_sample_pdf(tmp_path):
    result = preprocess_pdf(str(SAMPLE_PDF), str(tmp_path))

    assert result["total_pages"] == 14
    assert result["total_images"] == 21
    first = result["pages"][1]["images"][0]
    assert first["image_id"] == "page_2_image_1"
    assert (tmp_path / first["path"]).exists()
    assert first["width_px"] > 0
