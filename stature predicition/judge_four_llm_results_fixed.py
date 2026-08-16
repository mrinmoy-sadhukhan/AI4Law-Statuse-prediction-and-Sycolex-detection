#!/usr/bin/env python3
"""
judge_four_llm_results.py

Compare four candidate LLM outputs for the same cases using an independent
reasoning model. Supports:

1. Native Ollama API:
   POST /api/chat with JSON-schema structured output and optional thinking.

2. Generic OpenAI-compatible chat-completions API:
   POST /v1/chat/completions.

Recommended input layout
------------------------
cases.jsonl:
{"id":"ST-PRED-0001","fact":"...","statute_context":[{"section":"IPC 302","text":"..."}]}

result_a.jsonl:
{"id":"ST-PRED-0001","reasoning_traces":"...","explanation":{"IPC 302":["..."]}}

result_b.jsonl:
{"id":"ST-PRED-0001","reasoning_traces":"...","explanation":{"IPC 147":["..."]}}

result_c.jsonl:
{"id":"ST-PRED-0001","reasoning_traces":"...","explanation":{"IPC 302":["..."],"IPC 147":["..."]}}

result_d.jsonl:
{"id":"ST-PRED-0001","reasoning_traces":"...","explanation":{"IPC 302":["..."]}}

Suggested configuration mapping:
  A = both features enabled
  B = only the first feature enabled
  C = only the second feature enabled
  D = both features disabled

Example
-------
python judge_four_llm_results.py ^
  --cases task_1_statute_prediction.jsonl ^
  --result-a run_both_enabled.jsonl --name-a both_enabled ^
  --result-b run_first_only.jsonl --name-b first_enabled_only ^
  --result-c run_second_only.jsonl --name-c second_enabled_only ^
  --result-d run_both_disabled.jsonl --name-d both_disabled ^
  --provider ollama ^
  --base-url http://localhost:11434 ^
  --judge-model qwen3.5:27b ^
  --repeats 3 ^
  --output judged_results.jsonl

Notes
-----
- Set --repeats 3 or 5 to reduce one-call randomness and position bias.
- Candidates are shuffled and anonymized during every judge call.
- Incorrect model-reported score totals are automatically recomputed from components.
- For actual measured accuracy, supply gold labels and calculate metrics
  separately. This script performs evidence-based ranking when gold is absent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import requests


ID_KEYS = ("id", "doc_id", "case_id")
SECTION_PATTERN = re.compile(
    r"\b(?:IPC\s*)?(?:Section\s*)?(\d+[A-Z]?)\b",
    flags=re.IGNORECASE,
)


JUDGE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "winner_alias": {"type": "string", "enum": ["A", "B", "C", "D"]},
        "ranking_aliases": {
            "type": "array",
            "items": {"type": "string", "enum": ["A", "B", "C", "D"]},
            "minItems": 4,
            "maxItems": 4,
        },
        "confidence": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
        },
        "requires_human_review": {"type": "boolean"},
        "candidate_evaluations": {
            "type": "array",
            "minItems": 4,
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "alias": {"type": "string", "enum": ["A", "B", "C", "D"]},
                    "predicted_sections": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "legal_correctness": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 40,
                    },
                    "evidence_grounding": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 25,
                    },
                    "reasoning_quality": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 20,
                    },
                    "format_compliance": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 10,
                    },
                    "non_hallucination": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 5,
                    },
                    "total_score": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 100,
                    },
                    "critical_errors": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "assessment": {"type": "string"},
                },
                "required": [
                    "alias",
                    "predicted_sections",
                    "legal_correctness",
                    "evidence_grounding",
                    "reasoning_quality",
                    "format_compliance",
                    "non_hallucination",
                    "total_score",
                    "critical_errors",
                    "assessment",
                ],
                "additionalProperties": False,
            },
        },
        "decision_summary": {"type": "string"},
    },
    "required": [
        "winner_alias",
        "ranking_aliases",
        "confidence",
        "requires_human_review",
        "candidate_evaluations",
        "decision_summary",
    ],
    "additionalProperties": False,
}


SYSTEM_PROMPT = """You are an independent legal-output evaluator.

Your task is to compare exactly four candidate outputs for one legal case and
select the candidate most likely to be correct.

Important rules:
1. Judge only from the supplied case facts, supplied statute context, and
   explicit legal relationships visible in the input.
2. Do not prefer longer answers. Do not prefer Candidate A merely because it
   appears first.
3. Penalize unsupported sections, missed strongly supported sections,
   invented facts, non-verbatim evidence where verbatim evidence is required,
   contradictory reasoning, duplicate sections, and invalid output format.
4. A section must be supported by its legal ingredients, not merely mentioned
   somewhere in the case narrative.
5. Distinguish a substantive offence from collective-liability, attempt,
   abetment, conspiracy, common-intention, or unlawful-assembly provisions.
6. Use the local validation report as objective evidence, but independently
   inspect the candidates.
7. Return only the requested JSON object. Keep assessments concise. Do not
   expose private hidden reasoning or a token-by-token chain of thought.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use an independent reasoning model to rank four candidate outputs."
    )
    parser.add_argument("--cases", required=True, help="JSONL containing id and fact.")
    parser.add_argument("--result-a", required=True)
    parser.add_argument("--result-b", required=True)
    parser.add_argument("--result-c", required=True)
    parser.add_argument("--result-d", required=True)
    parser.add_argument("--name-a", default="both_enabled")
    parser.add_argument("--name-b", default="first_enabled_only")
    parser.add_argument("--name-c", default="second_enabled_only")
    parser.add_argument("--name-d", default="both_disabled")
    parser.add_argument("--output", default="judged_results.jsonl")

    parser.add_argument(
        "--provider",
        choices=("ollama", "openai_compatible"),
        default="ollama",
    )
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--api-key", default=os.getenv("JUDGE_API_KEY", ""))
    parser.add_argument("--judge-model", required=True)
    parser.add_argument(
        "--think",
        default="high",
        help='Ollama thinking setting: true, false, low, medium, high, or max.',
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Independent shuffled judge calls per case.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip IDs already present in the output file.",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=0,
        help="Process only this many cases; 0 means all.",
    )
    return parser.parse_args()


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: row must be a JSON object")
            rows.append(value)
    return rows


def get_id(row: Mapping[str, Any]) -> str:
    for key in ID_KEYS:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    raise ValueError(f"Row has none of the supported ID keys: {ID_KEYS}")


def index_by_id(rows: Iterable[Dict[str, Any]], source: str) -> Dict[str, Dict[str, Any]]:
    indexed: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        row_id = get_id(row)
        if row_id in indexed:
            raise ValueError(f"Duplicate ID {row_id!r} in {source}")
        indexed[row_id] = row
    return indexed


def extract_fact(case: Mapping[str, Any]) -> str:
    for key in ("fact", "case_fact", "text", "raw_text"):
        value = case.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(f"Case {get_id(case)!r} has no usable fact text")


def normalize_section(value: Any) -> str:
    text = str(value).strip().upper()
    text = re.sub(r"\s+", " ", text)
    match = re.search(r"(?:IPC\s*)?(?:SECTION\s*)?(\d+[A-Z]?)", text)
    if match:
        return f"IPC {match.group(1)}"
    return text


def extract_sections(candidate: Any) -> List[str]:
    sections: List[str] = []

    def add(value: Any) -> None:
        if value is None:
            return
        normalized = normalize_section(value)
        if normalized:
            sections.append(normalized)

    if isinstance(candidate, dict):
        # Common submission form: {"statute":[{"section":"IPC 302"}, ...]}
        statute = candidate.get("statute")
        if isinstance(statute, list):
            for item in statute:
                if isinstance(item, dict):
                    add(item.get("section"))
                else:
                    add(item)

        # New Task-1 form: {"explanation":{"IPC 302":[...], ...}}
        explanation = candidate.get("explanation")
        if isinstance(explanation, dict):
            for key in explanation:
                if str(key).strip():
                    add(key)

        # Other common fields.
        for key in ("selected_ipc_sections", "predicted_sections", "sections"):
            value = candidate.get(key)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        add(item.get("section"))
                    else:
                        add(item)

        if candidate.get("section") is not None:
            add(candidate.get("section"))

    # Keep first occurrence order.
    result: List[str] = []
    seen = set()
    for section in sections:
        if section not in seen:
            seen.add(section)
            result.append(section)
    return result


def collect_evidence_strings(value: Any, path: str = "$") -> List[Tuple[str, str]]:
    """Collect likely exact-fact/evidence strings from nested output."""
    found: List[Tuple[str, str]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            key_lower = str(key).lower()
            if key_lower in {
                "exact_fact",
                "exact_facts",
                "supporting_fact",
                "supporting_facts",
                "evidence",
                "fact_excerpt",
            }:
                if isinstance(child, str):
                    found.append((child_path, child))
                elif isinstance(child, list):
                    for index, item in enumerate(child):
                        if isinstance(item, str):
                            found.append((f"{child_path}[{index}]", item))
            found.extend(collect_evidence_strings(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(collect_evidence_strings(child, f"{path}[{index}]"))
    return found


def local_validate(candidate: Dict[str, Any], fact: str) -> Dict[str, Any]:
    sections = extract_sections(candidate)
    raw_sections: List[str] = []

    # Recover raw occurrences to identify duplicates.
    statute = candidate.get("statute")
    if isinstance(statute, list):
        for item in statute:
            if isinstance(item, dict) and item.get("section") is not None:
                raw_sections.append(normalize_section(item["section"]))
            elif not isinstance(item, dict):
                raw_sections.append(normalize_section(item))

    explanation = candidate.get("explanation")
    if isinstance(explanation, dict):
        raw_sections.extend(
            normalize_section(key) for key in explanation if str(key).strip()
        )

    counts = Counter(raw_sections)
    duplicates = sorted(section for section, count in counts.items() if count > 1)

    evidence_checks: List[Dict[str, Any]] = []
    for path, evidence in collect_evidence_strings(candidate):
        evidence_clean = evidence.strip()
        evidence_checks.append(
            {
                "path": path,
                "nonempty": bool(evidence_clean),
                "verbatim_substring": bool(evidence_clean) and evidence_clean in fact,
                "length": len(evidence_clean),
            }
        )

    has_reasoning = any(
        isinstance(candidate.get(key), (str, list, dict))
        and bool(candidate.get(key))
        for key in ("reasoning_trace", "reasoning_traces", "reasoning", "analysis")
    )

    return {
        "predicted_sections": sections,
        "section_count": len(sections),
        "duplicate_sections": duplicates,
        "has_reasoning": has_reasoning,
        "evidence_checks": evidence_checks,
        "all_detected_evidence_verbatim": (
            all(item["verbatim_substring"] for item in evidence_checks)
            if evidence_checks
            else None
        ),
    }


def parse_think(value: str) -> Any:
    lowered = value.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"low", "medium", "high", "max"}:
        return lowered
    raise ValueError("--think must be true, false, low, medium, high, or max")


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def make_user_prompt(
    case_id: str,
    fact: str,
    statute_context: Any,
    aliased_candidates: Sequence[Tuple[str, str, Dict[str, Any]]],
) -> str:
    candidates_payload = []
    for alias, _real_name, candidate in aliased_candidates:
        candidates_payload.append(
            {
                "alias": alias,
                "local_validation": local_validate(candidate, fact),
                "candidate_output": candidate,
            }
        )

    payload = {
        "case_id": case_id,
        "case_fact": fact,
        "statute_context": statute_context or [],
        "evaluation_weights": {
            "legal_correctness": 40,
            "evidence_grounding": 25,
            "reasoning_quality": 20,
            "format_compliance": 10,
            "non_hallucination": 5,
        },
        "candidates": candidates_payload,
    }

    return (
        "Evaluate the following case and four anonymized candidate outputs. "
        "Verify each total_score equals the sum of its five component scores. "
        "ranking_aliases must contain A, B, C, and D exactly once.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def post_json_with_retry(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: int,
    retries: int,
) -> Dict[str, Any]:
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("API returned a non-object JSON response")
            return data
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(min(2 ** (attempt - 1), 8))
    raise RuntimeError(f"Judge API failed after {retries} attempts: {last_error}")


def parse_json_text(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Fallback for providers that wrap JSON in prose or Markdown.
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("No JSON object found in model response")
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Judge response must be a JSON object")
    return parsed


def call_ollama(
    args: argparse.Namespace,
    system_prompt: str,
    user_prompt: str,
) -> Dict[str, Any]:
    url = args.base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": args.judge_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "format": JUDGE_SCHEMA,
        "stream": False,
        "think": parse_think(args.think),
        "options": {
            "temperature": args.temperature,
        },
    }
    raw = post_json_with_retry(
        url=url,
        payload=payload,
        headers={"Content-Type": "application/json"},
        timeout=args.timeout,
        retries=args.retries,
    )
    message = raw.get("message")
    if not isinstance(message, dict):
        raise ValueError(f"Unexpected Ollama response: {compact_json(raw)[:500]}")
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("Ollama response has no message.content string")
    return parse_json_text(content)


def call_openai_compatible(
    args: argparse.Namespace,
    system_prompt: str,
    user_prompt: str,
) -> Dict[str, Any]:
    url = args.base_url.rstrip("/")
    if not url.endswith("/v1/chat/completions"):
        url += "/v1/chat/completions"

    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    payload = {
        "model": args.judge_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": args.temperature,
        "response_format": {"type": "json_object"},
    }
    raw = post_json_with_retry(
        url=url,
        payload=payload,
        headers=headers,
        timeout=args.timeout,
        retries=args.retries,
    )
    choices = raw.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"Unexpected compatible API response: {compact_json(raw)[:500]}")
    content = choices[0].get("message", {}).get("content")
    if not isinstance(content, str):
        raise ValueError("Compatible API response has no message.content string")
    return parse_json_text(content)


def validate_judge_response(result: Dict[str, Any]) -> None:
    aliases = {"A", "B", "C", "D"}
    if result.get("winner_alias") not in aliases:
        raise ValueError("Invalid winner_alias")

    ranking = result.get("ranking_aliases")
    if not isinstance(ranking, list) or set(ranking) != aliases or len(ranking) != 4:
        raise ValueError("ranking_aliases must contain A, B, C, D exactly once")

    evaluations = result.get("candidate_evaluations")
    if not isinstance(evaluations, list) or len(evaluations) != 4:
        raise ValueError("candidate_evaluations must have exactly four items")

    evaluation_aliases = set()
    for evaluation in evaluations:
        if not isinstance(evaluation, dict):
            raise ValueError("Each candidate evaluation must be an object")
        alias = evaluation.get("alias")
        if alias not in aliases:
            raise ValueError("Invalid evaluation alias")
        evaluation_aliases.add(alias)

        component_limits = {
            "legal_correctness": 40,
            "evidence_grounding": 25,
            "reasoning_quality": 20,
            "format_compliance": 10,
            "non_hallucination": 5,
        }
        component_values: Dict[str, int] = {}
        for key, maximum in component_limits.items():
            try:
                value = int(evaluation[key])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid or missing {key} for {alias}") from exc
            if not 0 <= value <= maximum:
                raise ValueError(
                    f"Out-of-range {key} for {alias}: {value}; expected 0..{maximum}"
                )
            component_values[key] = value

        component_sum = sum(component_values.values())

        # Reasoning models occasionally make a simple addition mistake even when
        # all five component scores are valid. Do not discard the entire case for
        # that arithmetic error. Preserve the model-reported value for auditing,
        # then replace total_score with the deterministic component sum used by
        # aggregation.
        try:
            reported_total = int(evaluation.get("total_score", -1))
        except (TypeError, ValueError):
            reported_total = -1

        evaluation["reported_total_score"] = reported_total
        evaluation["total_score"] = component_sum
        evaluation["score_corrected"] = reported_total != component_sum

    if evaluation_aliases != aliases:
        raise ValueError("candidate_evaluations must cover A, B, C, D exactly once")


def deterministic_seed(case_id: str, repeat_index: int) -> int:
    digest = hashlib.sha256(f"{case_id}:{repeat_index}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def one_judgment(
    args: argparse.Namespace,
    case_id: str,
    fact: str,
    statute_context: Any,
    named_candidates: Sequence[Tuple[str, Dict[str, Any]]],
    repeat_index: int,
) -> Dict[str, Any]:
    shuffled = list(named_candidates)
    random.Random(deterministic_seed(case_id, repeat_index)).shuffle(shuffled)

    aliases = ["A", "B", "C", "D"]
    aliased = [
        (alias, real_name, candidate)
        for alias, (real_name, candidate) in zip(aliases, shuffled)
    ]
    alias_to_name = {alias: real_name for alias, real_name, _ in aliased}

    prompt = make_user_prompt(case_id, fact, statute_context, aliased)

    if args.provider == "ollama":
        result = call_ollama(args, SYSTEM_PROMPT, prompt)
    else:
        result = call_openai_compatible(args, SYSTEM_PROMPT, prompt)

    validate_judge_response(result)

    result["winner_name"] = alias_to_name[result["winner_alias"]]
    result["ranking_names"] = [
        alias_to_name[alias] for alias in result["ranking_aliases"]
    ]

    for evaluation in result["candidate_evaluations"]:
        evaluation["candidate_name"] = alias_to_name[evaluation["alias"]]

    result["alias_to_name"] = alias_to_name
    result["repeat_index"] = repeat_index
    return result


def aggregate_judgments(
    judgments: Sequence[Dict[str, Any]],
    candidate_names: Sequence[str],
) -> Dict[str, Any]:
    win_counts = Counter(judgment["winner_name"] for judgment in judgments)
    borda = Counter()
    score_lists: Dict[str, List[float]] = defaultdict(list)
    confidence_values: List[float] = []
    review_votes = 0

    for judgment in judgments:
        ranking = judgment["ranking_names"]
        for points, name in zip((4, 3, 2, 1), ranking):
            borda[name] += points

        confidence_values.append(float(judgment.get("confidence", 0.0)))
        review_votes += int(bool(judgment.get("requires_human_review")))

        for evaluation in judgment["candidate_evaluations"]:
            score_lists[evaluation["candidate_name"]].append(
                float(evaluation["total_score"])
            )

    mean_scores = {
        name: (
            sum(score_lists[name]) / len(score_lists[name])
            if score_lists[name]
            else 0.0
        )
        for name in candidate_names
    }

    # Winner order: most judge wins, then Borda, then mean score, then stable name.
    final_ranking = sorted(
        candidate_names,
        key=lambda name: (
            -win_counts[name],
            -borda[name],
            -mean_scores[name],
            name,
        ),
    )

    total_calls = len(judgments)
    winner = final_ranking[0]
    agreement = win_counts[winner] / total_calls if total_calls else 0.0

    return {
        "winner": winner,
        "final_ranking": final_ranking,
        "win_counts": dict(win_counts),
        "borda_points": dict(borda),
        "mean_total_scores": {
            name: round(mean_scores[name], 3) for name in candidate_names
        },
        "judge_agreement": round(agreement, 4),
        "mean_judge_confidence": round(
            sum(confidence_values) / len(confidence_values), 4
        ),
        "requires_human_review": (
            review_votes > total_calls / 2
            or win_counts[winner] <= total_calls / 2
        ),
    }


def completed_ids(path: str) -> set[str]:
    output = Path(path)
    if not output.exists():
        return set()
    # Retry prior error rows when --resume is used. Only successful aggregate
    # records count as completed.
    return {
        get_id(row)
        for row in read_jsonl(path)
        if isinstance(row.get("aggregate"), dict)
    }


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")

    cases = index_by_id(read_jsonl(args.cases), args.cases)
    result_a = index_by_id(read_jsonl(args.result_a), args.result_a)
    result_b = index_by_id(read_jsonl(args.result_b), args.result_b)
    result_c = index_by_id(read_jsonl(args.result_c), args.result_c)
    result_d = index_by_id(read_jsonl(args.result_d), args.result_d)

    common_ids = [
        case_id
        for case_id in cases
        if (
            case_id in result_a
            and case_id in result_b
            and case_id in result_c
            and case_id in result_d
        )
    ]
    if args.max_cases > 0:
        common_ids = common_ids[: args.max_cases]

    missing_summary = {
        "missing_in_a": sorted(set(cases) - set(result_a)),
        "missing_in_b": sorted(set(cases) - set(result_b)),
        "missing_in_c": sorted(set(cases) - set(result_c)),
        "missing_in_d": sorted(set(cases) - set(result_d)),
    }
    print(
        f"Cases={len(cases)}, comparable={len(common_ids)}, "
        f"missing A/B/C/D="
        f"{len(missing_summary['missing_in_a'])}/"
        f"{len(missing_summary['missing_in_b'])}/"
        f"{len(missing_summary['missing_in_c'])}/"
        f"{len(missing_summary['missing_in_d'])}"
    )

    already_done = completed_ids(args.output) if args.resume else set()
    mode = "a" if args.resume else "w"

    candidate_names = [args.name_a, args.name_b, args.name_c, args.name_d]
    with open(args.output, mode, encoding="utf-8") as output_handle:
        processed = 0
        for position, case_id in enumerate(common_ids, start=1):
            if case_id in already_done:
                continue

            case = cases[case_id]
            fact = extract_fact(case)
            statute_context = (
                case.get("statute_context")
                or case.get("ipc_statute_context")
                or case.get("retrieved_statutes")
                or []
            )
            named_candidates = [
                (args.name_a, result_a[case_id]),
                (args.name_b, result_b[case_id]),
                (args.name_c, result_c[case_id]),
                (args.name_d, result_d[case_id]),
            ]

            try:
                judgments = [
                    one_judgment(
                        args=args,
                        case_id=case_id,
                        fact=fact,
                        statute_context=statute_context,
                        named_candidates=named_candidates,
                        repeat_index=repeat_index,
                    )
                    for repeat_index in range(args.repeats)
                ]
                aggregate = aggregate_judgments(judgments, candidate_names)
                record = {
                    "id": case_id,
                    "judge_model": args.judge_model,
                    "provider": args.provider,
                    "candidate_names": candidate_names,
                    "local_validation": {
                        name: local_validate(candidate, fact)
                        for name, candidate in named_candidates
                    },
                    "aggregate": aggregate,
                    "judgments": judgments,
                }
            except Exception as exc:
                record = {
                    "id": case_id,
                    "judge_model": args.judge_model,
                    "provider": args.provider,
                    "error": f"{type(exc).__name__}: {exc}",
                }

            output_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_handle.flush()
            processed += 1

            status = (
                f"winner={record['aggregate']['winner']}, "
                f"agreement={record['aggregate']['judge_agreement']}"
                if "aggregate" in record
                else f"ERROR: {record['error']}"
            )
            print(f"[{position}/{len(common_ids)}] {case_id} -> {status}")

    print(f"Written {processed} records to {args.output}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"Fatal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
