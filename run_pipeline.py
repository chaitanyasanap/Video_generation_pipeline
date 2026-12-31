"""Run the circular -> storyboard pipeline end to end.

Usage:
    python run_pipeline.py --pdf data/sample/test_circular.pdf
    python run_pipeline.py --pdf my.pdf --output-dir output/my_run --force
    python run_pipeline.py --pdf my.pdf --start-from storyboard

Stages (all outputs go into one run directory):
    preprocess          -> document_extraction.json, images/
    text_understanding  -> text_understanding.json
    image_selection     -> contact_sheet_*.jpg, image_mapping.json, image_selection.json
    image_understanding -> image_understanding.json
    storyboard          -> storyboard.json, storyboard.md
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from core.config import PROJECT_ROOT, pipeline_settings

STAGES = [
    "preprocess",
    "text_understanding",
    "image_selection",
    "image_understanding",
    "storyboard",
]

STAGE_OUTPUTS = {
    "preprocess": "document_extraction.json",
    "text_understanding": "text_understanding.json",
    "image_selection": "image_selection.json",
    "image_understanding": "image_understanding.json",
    "storyboard": "storyboard.json",
}

logger = logging.getLogger("pipeline")


def run_pipeline(
    pdf_path: str,
    output_dir: str | None = None,
    force: bool = False,
    start_from: str | None = None,
    stop_after: str | None = None,
) -> dict:
    # Imported here so --help works without the API dependencies.
    from providers.vlm.gemini import GeminiProvider
    from stages.image_selection import run_image_selection
    from stages.image_understanding import understand_selected_images
    from stages.preprocess import preprocess_pdf
    from stages.storyboard import create_storyboard
    from stages.text_understanding import understand_text

    pdf = Path(pdf_path)
    if not pdf.exists():
        raise FileNotFoundError(f"PDF not found: {pdf}")

    settings = pipeline_settings()
    run_dir = Path(
        output_dir
        or PROJECT_ROOT / settings.get("output_root", "output") / pdf.stem
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = settings.get("checkpoint_enabled", True) and not force
    start_index = STAGES.index(start_from) if start_from else 0
    stop_index = STAGES.index(stop_after) if stop_after else len(STAGES) - 1

    paths = {stage: run_dir / name for stage, name in STAGE_OUTPUTS.items()}
    provider: GeminiProvider | None = None

    def get_provider() -> GeminiProvider:
        nonlocal provider
        if provider is None:
            provider = GeminiProvider()
            logger.info("Using model: %s", provider.model)
        return provider

    runners = {
        "preprocess": lambda: preprocess_pdf(str(pdf), str(run_dir)),
        "text_understanding": lambda: understand_text(
            str(paths["preprocess"]), str(run_dir), provider=get_provider()
        ),
        "image_selection": lambda: run_image_selection(
            str(paths["preprocess"]),
            str(paths["text_understanding"]),
            str(run_dir),
            provider=get_provider(),
        ),
        "image_understanding": lambda: understand_selected_images(
            str(paths["preprocess"]),
            str(paths["image_selection"]),
            str(run_dir),
            text_understanding_json=str(paths["text_understanding"]),
            provider=get_provider(),
        ),
        "storyboard": lambda: create_storyboard(
            str(paths["text_understanding"]),
            str(paths["image_understanding"]),
            str(run_dir),
            provider=get_provider(),
        ),
    }

    logger.info("Run directory: %s", run_dir)

    for index, stage in enumerate(STAGES):
        if index > stop_index:
            break

        output_exists = paths[stage].exists()
        if index < start_index or (checkpoints and output_exists):
            if not output_exists:
                raise FileNotFoundError(
                    f"Cannot skip '{stage}': {paths[stage]} does not exist."
                )
            logger.info("[%s] skipped (output exists: %s)", stage, paths[stage].name)
            continue

        logger.info("[%s] running...", stage)
        started = time.monotonic()
        runners[stage]()
        logger.info("[%s] done in %.1fs", stage, time.monotonic() - started)

    return {stage: str(path) for stage, path in paths.items() if path.exists()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pdf", required=True, help="Path to the circular PDF")
    parser.add_argument("--output-dir", help="Run directory (default: output/<pdf name>)")
    parser.add_argument("--force", action="store_true", help="Re-run all stages, ignoring checkpoints")
    parser.add_argument("--start-from", choices=STAGES, help="Re-run from this stage onward")
    parser.add_argument("--stop-after", choices=STAGES, help="Stop after this stage")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        stream=sys.stdout,
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpcore", "google_genai", "pdfminer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # --start-from implies re-running that stage and everything after it.
    force = args.force or bool(args.start_from)

    try:
        outputs = run_pipeline(
            args.pdf,
            output_dir=args.output_dir,
            force=force,
            start_from=args.start_from,
            stop_after=args.stop_after,
        )
    except Exception as error:
        logger.error("Pipeline failed: %s", error)
        if args.verbose:
            raise
        return 1

    print("\nPipeline outputs:")
    for stage, path in outputs.items():
        print(f"  {stage:<20} {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
