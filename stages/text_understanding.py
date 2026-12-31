"""Stage 2: VLM understanding of the extracted text and tables."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from core.config import stage_settings
from providers.vlm.gemini import GeminiProvider
from utils.json_utils import read_json, write_json

logger = logging.getLogger(__name__)

REQUIRED_KEYS = (
    "document_identity",
    "document_purpose",
    "technical_conditions",
    "diagnostic_procedures",
    "decision_rules",
    "corrective_actions",
    "technical_specifications",
    "exceptions_and_special_cases",
    "warnings_and_precautions",
    "external_references",
    "document_coverage",
    "unresolved_questions",
)

PROMPT_TEMPLATE = """
You are a senior automotive technical documentation analyst.

Your task is to convert a manufacturer's vehicle technical bulletin
into a detailed and accurate technical knowledge base for mechanic
training.

The knowledge base will be used to create instructional videos that
show a mechanic what is wrong with the vehicle, how to diagnose and
inspect it, and the documented corrective actions.

This is NOT a general summarisation task. Preserve the technical
meaning, conditions, exceptions and relationships in the source.

DOCUMENT (page-by-page text and tables, JSON):
{document}

==================================================
ANALYSIS REQUIREMENTS
==================================================

1. DOCUMENT IDENTITY: bulletin number, title, publication and
   revision date, manufacturer, vehicle models and model years,
   engine/transmission, regions or other applicability limits.

2. TECHNICAL CONDITIONS: every distinct condition described.
   Capture component, observed condition, symptoms, stated causes,
   technical explanation and source pages. Do not merge different
   conditions merely because they involve the same component.

3. DIAGNOSTIC PROCEDURES: every inspection or diagnostic procedure:
   what to inspect, component, method/tool specified, what to look
   for, measurements, source pages. Preserve step order.

4. DECISION RULES: every conditional decision as IF <condition>
   THEN <documented action/outcome>. Preserve exact thresholds and
   units. Never convert a conditional instruction into a universal
   repair recommendation.

5. CORRECTIVE ACTIONS: trigger condition, recommended repair or
   replacement, components affected, whether reuse is permitted,
   whether further diagnosis is required, whether a larger assembly
   replacement is required or may be considered. Use the field
   "obligation" to record exactly one of: "must", "should", "may",
   "do not" - as stated by the document.

6. EXCEPTIONS AND SPECIAL CASES: conditions that look abnormal but
   are normal, situations where replacement is explicitly
   discouraged, situations requiring further diagnosis, applicability
   limits.

7. TECHNICAL SPECIFICATIONS: every measurement, tolerance,
   acceptance limit, part number and reference number with the
   original value and unit.

8. SAFETY AND PRECAUTIONS: safety warnings, handling instructions,
   legal requirements, checks required before repairs, escalation
   instructions.

9. EXTERNAL REFERENCES: other bulletins, Service Information (SI),
   procedures (e.g. PI numbers). Do not invent their contents;
   record what additional information is required.

10. SOURCE EVIDENCE: for each finding include a SHORT verbatim quote
    (max ~30 words) from the document that supports it. Never
    fabricate quotations.

11. DOCUMENT COVERAGE: classify every page (technical instructions,
    specifications, warnings, revision history, administrative).
    Do not silently skip pages.

==================================================
STRICT TECHNICAL RULES
==================================================

- Use only the supplied document text and tables.
- Do not use general automotive knowledge to invent procedures,
  tools, torque values, tolerances, parts or repair sequences.
- Do not assume a component is defective merely because a visual
  condition is mentioned.
- Preserve conditional language and exceptions.
- Separate explicit manufacturer instructions from interpretation.
- If the document is ambiguous, flag it in unresolved_questions.
- Be complete but concise: avoid repeating the same quote many times.

==================================================
OUTPUT FORMAT
==================================================

Return ONLY valid JSON with exactly this structure:

{{
  "document_identity": {{
    "bulletin_number": "",
    "title": "",
    "manufacturer": "",
    "publication_date": "",
    "revision": "",
    "vehicle_applicability": [],
    "regions": [],
    "source_pages": []
  }},
  "document_purpose": "",
  "technical_conditions": [
    {{
      "condition_id": "COND-01",
      "component": "",
      "observed_condition": "",
      "is_normal_per_document": false,
      "symptoms": [],
      "stated_causes": [],
      "technical_explanation": "",
      "source_pages": [],
      "source_evidence": []
    }}
  ],
  "diagnostic_procedures": [
    {{
      "procedure_id": "DIAG-01",
      "component": "",
      "inspection_objective": "",
      "steps": [],
      "tools_or_methods": [],
      "observations_to_check": [],
      "measurements": [],
      "source_pages": [],
      "source_evidence": []
    }}
  ],
  "decision_rules": [
    {{
      "rule_id": "RULE-01",
      "condition": "",
      "criteria": "",
      "outcome": "",
      "required_action": "",
      "source_page": 0,
      "source_evidence": []
    }}
  ],
  "corrective_actions": [
    {{
      "action_id": "ACT-01",
      "trigger_condition": "",
      "action": "",
      "obligation": "must | should | may | do not",
      "components_involved": [],
      "reuse_allowed": "",
      "further_diagnosis_required": "",
      "assembly_replacement": "",
      "source_pages": [],
      "source_evidence": []
    }}
  ],
  "technical_specifications": [
    {{
      "parameter": "",
      "value": "",
      "unit": "",
      "context": "",
      "source_page": 0,
      "source_evidence": []
    }}
  ],
  "exceptions_and_special_cases": [
    {{
      "condition": "",
      "exception": "",
      "implication": "",
      "source_page": 0,
      "source_evidence": []
    }}
  ],
  "warnings_and_precautions": [
    {{
      "warning": "",
      "when_applicable": "",
      "source_page": 0,
      "source_evidence": []
    }}
  ],
  "external_references": [
    {{
      "reference": "",
      "context": "",
      "additional_information_required": "",
      "source_page": 0
    }}
  ],
  "document_coverage": [
    {{
      "page": 0,
      "content_type": "",
      "technical_information_present": true
    }}
  ],
  "unresolved_questions": []
}}
"""


def build_document_content(document: dict) -> list[dict]:
    """Page-by-page text and tables, preserving page numbers."""

    return [
        {
            "page_number": page["page_number"],
            "text": page.get("text", ""),
            "tables": page.get("tables", []),
        }
        for page in document["pages"]
    ]


def understand_text(
    extraction_json: str,
    output_dir: str,
    provider: GeminiProvider | None = None,
) -> dict:
    """Build a source-grounded technical knowledge base from the text.

    Writes <output_dir>/text_understanding.json (and the raw response
    to text_understanding_raw.txt).
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    document = read_json(extraction_json)
    settings = stage_settings("text_understanding")

    prompt = PROMPT_TEMPLATE.format(
        document=json.dumps(build_document_content(document), ensure_ascii=False)
    )

    logger.info("Text understanding: sending %s pages to the VLM...", len(document["pages"]))

    gemini = provider or GeminiProvider()
    result = gemini.generate_json(
        prompt,
        max_output_tokens=settings.get("max_output_tokens", 32768),
        raw_output_path=output_dir / "text_understanding_raw.txt",
    )

    if not isinstance(result, dict):
        raise ValueError("Text understanding did not return a JSON object.")

    missing = [key for key in REQUIRED_KEYS if key not in result]
    if missing:
        logger.warning("Text understanding is missing keys: %s", missing)
        for key in missing:
            result[key] = "" if key == "document_purpose" else (
                {} if key == "document_identity" else []
            )

    result["source_pdf"] = document["source_pdf"]

    output_path = write_json(output_dir / "text_understanding.json", result)

    logger.info(
        "Text understanding done: conditions=%s procedures=%s rules=%s actions=%s -> %s",
        len(result["technical_conditions"]),
        len(result["diagnostic_procedures"]),
        len(result["decision_rules"]),
        len(result["corrective_actions"]),
        output_path,
    )

    return result
