# Tata AI Video Pipeline

Turns a vehicle technical circular (PDF) into a **storyboard for a mechanic
training video**: what is wrong with the vehicle, how to inspect/diagnose
it, and the documented steps to fix it. All facts come from the circular.

## Pipeline

```
PDF
 └─ 1. preprocess           text + tables -> document_extraction.json, images -> images/
     ├─ 2. text_understanding   VLM reads the text JSON -> text_understanding.json
     ├─ 3. image_selection      VLM picks useful images (contact sheets) -> image_selection.json
     └─ 4. image_understanding  VLM studies selected images -> image_understanding.json
         └─ 5. storyboard       VLM fuses text + image understanding (+ images)
                                -> storyboard_draft.json -> fact-check -> storyboard.json / storyboard.md
```

The storyboard gives each scene: narration, on-screen text, visual type, the
source image IDs/paths from the circular, a self-contained
`video_generation_prompt`, annotations, cited facts and source pages. These
are the inputs for the video-generation model later on.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
copy .env.example .env   # then put your GEMINI_API_KEY in .env
```

## Run

```powershell
.\.venv\Scripts\python run_pipeline.py --pdf data/sample/test_circular.pdf
```

Outputs go to `output/<pdf name>/`. Stages with existing outputs are skipped
(checkpointing). Useful flags:

| Flag | Effect |
| --- | --- |
| `--force` | Re-run every stage |
| `--start-from storyboard` | Re-run from that stage onward (reuse earlier outputs) |
| `--stop-after image_understanding` | Stop early |
| `--output-dir output/my_run` | Custom run directory |
| `-v` | Debug logging and full tracebacks |

## Configuration (`config/settings.yaml`)

- `vlm.model` (or `GEMINI_MODEL` in `.env`), temperature, token budgets, thinking level.
- Rate limiting: `max_retries`, `retry_*`, `min_seconds_between_requests`.
  Defaults suit the **free tier** (429/503 are retried with the API's suggested
  delay; daily-quota exhaustion stops with a clear message). With a paid key,
  set `min_seconds_between_requests: 0` and consider a stronger model.
- Per-stage settings: output budgets, contact-sheet layout, images per
  request, storyboard target duration, `self_review` fact-check pass.

## Tests

```powershell
.\.venv\Scripts\python -m pytest tests/test_offline.py   # offline, no API calls
.\.venv\Scripts\python -m tests.test_storyboard          # manual, uses the API
```

The other `tests/test_*.py` files are manual per-stage scripts (run with
`python -m tests.<name>` from the project root).

## Layout

| Path | Purpose |
| --- | --- |
| `run_pipeline.py` | End-to-end runner with checkpoints |
| `core/config.py` | Loads `config/settings.yaml` |
| `providers/vlm/gemini.py` | Gemini provider: retries, rate limiting, JSON mode, truncation recovery |
| `stages/` | One module per stage (`understand.py` is a legacy prototype, unused) |
| `utils/` | JSON parsing and path helpers |
| `providers/tts`, `providers/video` | Reserved for the later video-generation step |
