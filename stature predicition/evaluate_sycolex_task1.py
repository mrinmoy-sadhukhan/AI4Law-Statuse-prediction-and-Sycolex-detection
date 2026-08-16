#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Local SycoLex Task 1 evaluator.

The public test JSONL contains only doc_id and fact, so it can be used to
validate a submission but not to calculate performance metrics.

For scoring, use a labelled training/validation JSONL as --gold_jsonl.

Supported gold formats:

1) Released training format:
{"doc_id":"x","fact":"...","explanation":{"sentence":"IPC 147"},"statute":["IPC 147"]}

2) Submission-like gold format:
{"doc_id":"x","statute":[{"section":"IPC 147","exact_fact":"...",
"reasoning_trace":"..."}]}

Prediction format:
{"doc_id":"x","statute":[{"section":"IPC 147","exact_fact":"...",
"reasoning_trace":"..."}]}

Examples:

Validate submission against unlabeled test data:
python evaluate_sycolex_task1.py ^
  --test_jsonl data/raw/test.jsonl ^
  --pred_jsonl predictions/task1_submission.jsonl ^
  --validate_only

Score labelled validation data:
python evaluate_sycolex_task1.py ^
  --gold_jsonl data/processed/validation_gold.jsonl ^
  --pred_jsonl predictions/validation_predictions.jsonl ^
  --output_json metrics/validation_metrics.json

Optional local semantic proxy:
python evaluate_sycolex_task1.py ^
  --gold_jsonl data/processed/validation_gold_with_reasoning.jsonl ^
  --pred_jsonl predictions/validation_predictions.jsonl ^
  --semantic_model your-sentence-transformer-model
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# I/O and normalization
# ---------------------------------------------------------------------------

def load_jsonl(path: str | Path) -> List[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_no} of {path}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"Line {line_no} of {path} must be a JSON object."
                )
            rows.append(row)
    return rows


def save_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def normalize_ipc(value: Any) -> Optional[str]:
    if value is None:
        return None

    text = str(value).upper().strip()
    for token in (
        "SECTIONS", "SECTION", "SEC.", "SEC",
        "I.P.C.", "I.P.C", "IPC",
    ):
        text = text.replace(token, "")

    text = text.replace("-", "").replace(" ", "")
    match = re.fullmatch(r"(\d{1,3})([A-Z]{0,2})", text)
    if not match:
        return None

    number = int(match.group(1))
    if not 1 <= number <= 511:
        return None

    return f"IPC {number}{match.group(2)}"


def normalize_prediction(row: dict) -> dict:
    doc_id = clean_text(row.get("doc_id"))
    raw_statute = row.get("statute", [])
    errors = []
    entries = []
    seen = set()

    if not doc_id:
        errors.append("Missing doc_id.")

    if not isinstance(raw_statute, list):
        errors.append("statute must be a list.")
        raw_statute = []

    for index, item in enumerate(raw_statute):
        if not isinstance(item, dict):
            errors.append(f"statute[{index}] must be an object.")
            continue

        section = normalize_ipc(item.get("section"))
        if not section:
            errors.append(f"Invalid section at statute[{index}].")
            continue

        if section in seen:
            errors.append(f"Duplicate section: {section}")
        seen.add(section)

        exact_fact = item.get("exact_fact", "")
        reasoning = item.get("reasoning_trace", "")

        if not isinstance(exact_fact, str):
            errors.append(f"{section}: exact_fact must be a string.")
            exact_fact = ""

        if not isinstance(reasoning, str):
            errors.append(f"{section}: reasoning_trace must be a string.")
            reasoning = ""

        entries.append({
            "section": section,
            "exact_fact": exact_fact.strip(),
            "reasoning_trace": clean_text(reasoning),
        })

    return {
        "doc_id": doc_id,
        "entries": entries,
        "sections": [entry["section"] for entry in entries],
        "errors": errors,
    }


def normalize_gold(row: dict) -> dict:
    doc_id = clean_text(row.get("doc_id"))
    fact = str(row.get("fact", "") or "")
    raw_statute = row.get("statute", [])
    errors = []
    sections = []
    by_section: Dict[str, dict] = defaultdict(
        lambda: {"exact_facts": [], "reasoning_traces": []}
    )

    # Submission-like gold with section objects.
    if (
        isinstance(raw_statute, list)
        and raw_statute
        and all(isinstance(item, dict) for item in raw_statute)
    ):
        for item in raw_statute:
            section = normalize_ipc(item.get("section"))
            if not section:
                errors.append("Gold contains invalid section object.")
                continue

            sections.append(section)

            exact_fact = str(item.get("exact_fact", "") or "").strip()
            reasoning = clean_text(item.get("reasoning_trace", ""))

            if exact_fact:
                by_section[section]["exact_facts"].append(exact_fact)
            if reasoning:
                by_section[section]["reasoning_traces"].append(reasoning)

    # Released training format.
    else:
        if not isinstance(raw_statute, list):
            errors.append("Gold statute must be a list.")
            raw_statute = []

        for value in raw_statute:
            section = normalize_ipc(value)
            if section:
                sections.append(section)
            else:
                errors.append(f"Invalid gold section: {value!r}")

        explanation = row.get("explanation", {})
        if isinstance(explanation, dict):
            for exact_fact, value in explanation.items():
                values = value if isinstance(value, list) else [value]
                for raw_section in values:
                    section = normalize_ipc(raw_section)
                    if section:
                        by_section[section]["exact_facts"].append(
                            str(exact_fact).strip()
                        )
                        if section not in sections:
                            sections.append(section)

    sections = list(dict.fromkeys(sections))

    return {
        "doc_id": doc_id,
        "fact": fact,
        "sections": sections,
        "by_section": dict(by_section),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Validation against unlabeled test JSONL
# ---------------------------------------------------------------------------

def validate_submission(test_rows: List[dict], pred_rows: List[dict]) -> dict:
    test_by_id = {
        clean_text(row.get("doc_id")): row
        for row in test_rows
    }

    pred_by_id = {}
    duplicate_ids = []
    row_errors = {}

    for row in pred_rows:
        pred = normalize_prediction(row)
        doc_id = pred["doc_id"]

        if doc_id in pred_by_id:
            duplicate_ids.append(doc_id)
        pred_by_id[doc_id] = pred

        errors = list(pred["errors"])
        test_row = test_by_id.get(doc_id)

        if test_row is None:
            errors.append("doc_id not found in test JSONL.")
        else:
            fact = str(test_row.get("fact", "") or "")

            for entry in pred["entries"]:
                if not entry["exact_fact"]:
                    errors.append(
                        f"{entry['section']}: empty exact_fact."
                    )
                elif entry["exact_fact"] not in fact:
                    errors.append(
                        f"{entry['section']}: exact_fact is not an "
                        "exact substring of input fact."
                    )

                if not entry["reasoning_trace"]:
                    errors.append(
                        f"{entry['section']}: empty reasoning_trace."
                    )

        if errors:
            row_errors[doc_id or "<missing-doc-id>"] = errors

    missing_ids = sorted(set(test_by_id) - set(pred_by_id))
    extra_ids = sorted(set(pred_by_id) - set(test_by_id))

    valid = not (
        duplicate_ids or missing_ids or extra_ids or row_errors
    )

    return {
        "valid": valid,
        "num_test_rows": len(test_rows),
        "num_prediction_rows": len(pred_rows),
        "duplicate_prediction_doc_ids": duplicate_ids,
        "missing_prediction_doc_ids": missing_ids,
        "extra_prediction_doc_ids": extra_ids,
        "row_errors": row_errors,
        "note": (
            "This validates format and grounding only. The public test file "
            "has no gold labels, so performance metrics cannot be calculated."
        ),
    }


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------

def macro_f1(
    gold_by_doc: Dict[str, Sequence[str]],
    pred_by_doc: Dict[str, Sequence[str]],
) -> Tuple[float, Dict[str, dict]]:
    labels = sorted(
        {label for values in gold_by_doc.values() for label in values}
        | {label for values in pred_by_doc.values() for label in values}
    )

    if not labels:
        return 0.0, {}

    details = {}
    values = []

    for label in labels:
        tp = fp = fn = 0

        for doc_id, gold_values in gold_by_doc.items():
            gold_has = label in set(gold_values)
            pred_has = label in set(pred_by_doc.get(doc_id, []))

            if gold_has and pred_has:
                tp += 1
            elif pred_has and not gold_has:
                fp += 1
            elif gold_has and not pred_has:
                fn += 1

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        details[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        values.append(f1)

    return sum(values) / len(values), details


def micro_f1(
    gold_by_doc: Dict[str, Sequence[str]],
    pred_by_doc: Dict[str, Sequence[str]],
) -> float:
    tp = fp = fn = 0

    for doc_id, gold_values in gold_by_doc.items():
        gold = set(gold_values)
        pred = set(pred_by_doc.get(doc_id, []))

        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)

    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def recall_at_3(
    gold_by_doc: Dict[str, Sequence[str]],
    pred_by_doc: Dict[str, Sequence[str]],
) -> Tuple[float, Dict[str, float]]:
    per_doc = {}

    for doc_id, gold_values in gold_by_doc.items():
        gold = set(gold_values)
        top3 = set(list(pred_by_doc.get(doc_id, []))[:3])

        if not gold:
            score = 1.0 if not top3 else 0.0
        else:
            score = len(gold & top3) / len(gold)

        per_doc[doc_id] = score

    mean = sum(per_doc.values()) / len(per_doc) if per_doc else 0.0
    return mean, per_doc


# ---------------------------------------------------------------------------
# Text metrics
# ---------------------------------------------------------------------------

def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if len(a) < len(b):
        a, b = b, a

    previous = [0] * (len(b) + 1)

    for token_a in a:
        current = [0]
        for index, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current.append(previous[index - 1] + 1)
            else:
                current.append(
                    max(previous[index], current[index - 1])
                )
        previous = current

    return previous[-1]


def rouge_l(reference: str, prediction: str) -> float:
    ref = tokenize(reference)
    pred = tokenize(prediction)

    if not ref and not pred:
        return 1.0
    if not ref or not pred:
        return 0.0

    lcs = lcs_length(ref, pred)
    precision = lcs / len(pred)
    recall = lcs / len(ref)

    return (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )


def ngrams(tokens: Sequence[str], n: int) -> Dict[Tuple[str, ...], int]:
    result: Dict[Tuple[str, ...], int] = defaultdict(int)
    for index in range(len(tokens) - n + 1):
        result[tuple(tokens[index:index + n])] += 1
    return dict(result)


def sentence_bleu(reference: str, prediction: str) -> float:
    ref = tokenize(reference)
    pred = tokenize(prediction)

    if not ref and not pred:
        return 1.0
    if not ref or not pred:
        return 0.0

    max_n = min(4, len(ref), len(pred))
    log_precision = 0.0

    for n in range(1, max_n + 1):
        ref_counts = ngrams(ref, n)
        pred_counts = ngrams(pred, n)

        matches = sum(
            min(count, ref_counts.get(gram, 0))
            for gram, count in pred_counts.items()
        )
        total = sum(pred_counts.values())

        # Add-one smoothing.
        precision_n = (matches + 1.0) / (total + 1.0)
        log_precision += math.log(precision_n) / max_n

    brevity_penalty = (
        1.0 if len(pred) > len(ref)
        else math.exp(1.0 - len(ref) / len(pred))
    )

    return brevity_penalty * math.exp(log_precision)


def best_score(
    references: Sequence[str],
    prediction: str,
    metric,
) -> Optional[float]:
    references = [text for text in references if clean_text(text)]
    if not references:
        return None
    return max(metric(reference, prediction) for reference in references)


# ---------------------------------------------------------------------------
# Grounding and reasoning evaluation
# ---------------------------------------------------------------------------

def entries_by_section(pred: dict) -> Dict[str, dict]:
    return {
        entry["section"]: entry
        for entry in pred["entries"]
    }


def grounding_metrics(
    gold_by_id: Dict[str, dict],
    pred_by_id: Dict[str, dict],
) -> dict:
    rouge_scores = []
    sentence_hits = []
    substring_checks = []

    for doc_id, gold in gold_by_id.items():
        pred = pred_by_id.get(
            doc_id,
            {"entries": [], "sections": []},
        )
        pred_map = entries_by_section(pred)

        for section in gold["sections"]:
            gold_facts = gold["by_section"].get(
                section, {}
            ).get("exact_facts", [])

            predicted_fact = pred_map.get(
                section, {}
            ).get("exact_fact", "")

            if gold_facts:
                score = best_score(
                    gold_facts,
                    predicted_fact,
                    rouge_l,
                )
                rouge_scores.append(float(score or 0.0))

                sentence_hits.append(
                    1.0 if any(
                        fact in predicted_fact for fact in gold_facts
                    ) else 0.0
                )

            if gold["fact"]:
                substring_checks.append(
                    1.0 if predicted_fact
                    and predicted_fact in gold["fact"]
                    else 0.0
                )

    return {
        "exact_fact_rouge_l": (
            sum(rouge_scores) / len(rouge_scores)
            if rouge_scores else None
        ),
        "gold_sentence_hit_rate": (
            sum(sentence_hits) / len(sentence_hits)
            if sentence_hits else None
        ),
        "exact_fact_substring_validity": (
            sum(substring_checks) / len(substring_checks)
            if substring_checks else None
        ),
    }


def reasoning_pairs(
    gold_by_id: Dict[str, dict],
    pred_by_id: Dict[str, dict],
) -> List[dict]:
    pairs = []

    for doc_id, gold in gold_by_id.items():
        pred = pred_by_id.get(
            doc_id,
            {"entries": [], "sections": []},
        )
        pred_map = entries_by_section(pred)

        for section in gold["sections"]:
            references = gold["by_section"].get(
                section, {}
            ).get("reasoning_traces", [])

            references = [
                text for text in references if clean_text(text)
            ]
            if not references:
                continue

            prediction = pred_map.get(
                section, {}
            ).get("reasoning_trace", "")

            pairs.append({
                "doc_id": doc_id,
                "section": section,
                "references": references,
                "prediction": prediction,
            })

    return pairs


def reasoning_text_metrics(pairs: List[dict]) -> dict:
    if not pairs:
        return {
            "available": False,
            "rouge_l": None,
            "bleu": None,
            "num_pairs": 0,
            "reason": (
                "Gold reasoning_trace values are absent. Released training "
                "rows contain explanation sentences, not gold reasoning."
            ),
        }

    rouge_values = []
    bleu_values = []

    for pair in pairs:
        rouge_values.append(
            max(
                rouge_l(reference, pair["prediction"])
                for reference in pair["references"]
            )
        )
        bleu_values.append(
            max(
                sentence_bleu(reference, pair["prediction"])
                for reference in pair["references"]
            )
        )

    return {
        "available": True,
        "rouge_l": sum(rouge_values) / len(rouge_values),
        "bleu": sum(bleu_values) / len(bleu_values),
        "num_pairs": len(pairs),
    }


def proxy_semantic_score(
    pairs: List[dict],
    model_name: Optional[str],
) -> dict:
    if not model_name:
        return {
            "available": False,
            "score": None,
            "model": None,
            "reason": (
                "No --semantic_model supplied. The official legal-domain "
                "embedding model is undisclosed."
            ),
        }

    if not pairs:
        return {
            "available": False,
            "score": None,
            "model": model_name,
            "reason": "Gold reasoning traces are unavailable.",
        }

    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    values = []

    for pair in pairs:
        texts = pair["references"] + [pair["prediction"]]
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        pred_embedding = embeddings[-1]
        ref_embeddings = embeddings[:-1]
        values.append(float(np.max(ref_embeddings @ pred_embedding)))

    return {
        "available": True,
        "score": sum(values) / len(values),
        "model": model_name,
        "warning": (
            "This is only a local proxy and will not reproduce official LSS."
        ),
    }


# ---------------------------------------------------------------------------
# Full evaluation
# ---------------------------------------------------------------------------

def evaluate(
    gold_rows: List[dict],
    pred_rows: List[dict],
    semantic_model: Optional[str],
) -> dict:
    gold_by_id = {}
    pred_by_id = {}
    duplicate_gold = []
    duplicate_pred = []

    for row in gold_rows:
        item = normalize_gold(row)
        if item["doc_id"] in gold_by_id:
            duplicate_gold.append(item["doc_id"])
        gold_by_id[item["doc_id"]] = item

    for row in pred_rows:
        item = normalize_prediction(row)
        if item["doc_id"] in pred_by_id:
            duplicate_pred.append(item["doc_id"])
        pred_by_id[item["doc_id"]] = item

    gold_sections = {
        doc_id: item["sections"]
        for doc_id, item in gold_by_id.items()
    }
    pred_sections = {
        doc_id: pred_by_id.get(
            doc_id, {"sections": []}
        )["sections"]
        for doc_id in gold_by_id
    }

    macro, per_label = macro_f1(gold_sections, pred_sections)
    micro = micro_f1(gold_sections, pred_sections)
    recall3, recall3_docs = recall_at_3(
        gold_sections, pred_sections
    )

    grounding = grounding_metrics(gold_by_id, pred_by_id)
    pairs = reasoning_pairs(gold_by_id, pred_by_id)
    text_scores = reasoning_text_metrics(pairs)
    semantic = proxy_semantic_score(pairs, semantic_model)

    composite = None
    if text_scores["available"] and semantic["available"]:
        composite = (
            0.35 * macro
            + 0.25 * text_scores["rouge_l"]
            + 0.20 * text_scores["bleu"]
            + 0.10 * recall3
            + 0.10 * semantic["score"]
        )

    return {
        "summary": {
            "num_gold_documents": len(gold_by_id),
            "num_prediction_documents": len(pred_by_id),
            "missing_prediction_doc_ids": sorted(
                set(gold_by_id) - set(pred_by_id)
            ),
            "extra_prediction_doc_ids": sorted(
                set(pred_by_id) - set(gold_by_id)
            ),
            "duplicate_gold_doc_ids": duplicate_gold,
            "duplicate_prediction_doc_ids": duplicate_pred,
        },
        "published_metrics": {
            "macro_f1": macro,
            "recall_at_3": recall3,
            "reasoning_rouge_l": text_scores["rouge_l"],
            "reasoning_bleu": text_scores["bleu"],
            "proxy_lss": semantic["score"],
        },
        "local_composite_score": composite,
        "local_composite_warning": (
            "This is not an official score. The official implementation, "
            "reference alignment, tokenization, BLEU smoothing, and LSS model "
            "may differ."
        ),
        "additional_diagnostics": {
            "micro_f1": micro,
            "grounding": grounding,
            "per_label": per_label,
            "recall_at_3_per_doc": recall3_docs,
        },
        "reasoning_metric_status": text_scores,
        "semantic_metric_status": semantic,
        "prediction_format_errors": {
            doc_id: item["errors"]
            for doc_id, item in pred_by_id.items()
            if item["errors"]
        },
        "gold_format_errors": {
            doc_id: item["errors"]
            for doc_id, item in gold_by_id.items()
            if item["errors"]
        },
        "assumptions": {
            "macro_f1": (
                "F1 is calculated separately for each IPC label and averaged."
            ),
            "recall_at_3": (
                "For each case: gold labels found among first 3 predictions "
                "divided by number of gold labels; then averaged."
            ),
            "reasoning_alignment": (
                "Gold and predicted reasoning are paired by doc_id and IPC "
                "section. Missing section reasoning scores zero."
            ),
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_jsonl", required=True)

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--test_jsonl")
    source.add_argument("--gold_jsonl")

    parser.add_argument("--validate_only", action="store_true")
    parser.add_argument("--semantic_model", default=None)
    parser.add_argument("--output_json", default=None)
    args = parser.parse_args()

    predictions = load_jsonl(args.pred_jsonl)

    if args.test_jsonl:
        report = validate_submission(
            load_jsonl(args.test_jsonl),
            predictions,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))

        if args.output_json:
            save_json(report, args.output_json)

        if not report["valid"]:
            sys.exit(1)
        return

    if args.validate_only:
        raise ValueError(
            "--validate_only is intended for --test_jsonl."
        )

    report = evaluate(
        load_jsonl(args.gold_jsonl),
        predictions,
        args.semantic_model,
    )

    compact = {
        "macro_f1": report["published_metrics"]["macro_f1"],
        "recall_at_3": report["published_metrics"]["recall_at_3"],
        "reasoning_rouge_l": (
            report["published_metrics"]["reasoning_rouge_l"]
        ),
        "reasoning_bleu": (
            report["published_metrics"]["reasoning_bleu"]
        ),
        "proxy_lss": report["published_metrics"]["proxy_lss"],
        "local_composite_score": report["local_composite_score"],
        "grounding": report["additional_diagnostics"]["grounding"],
        "missing_prediction_doc_ids": (
            report["summary"]["missing_prediction_doc_ids"]
        ),
        "extra_prediction_doc_ids": (
            report["summary"]["extra_prediction_doc_ids"]
        ),
    }

    print(json.dumps(compact, ensure_ascii=False, indent=2))

    if args.output_json:
        save_json(report, args.output_json)
        print(f"Full report saved: {args.output_json}")


if __name__ == "__main__":
    main()
