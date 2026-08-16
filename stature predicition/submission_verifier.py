import json
import re
import sys
from pathlib import Path


EXPECTED_KEYS = {
    "id",
    "fact",
    "reasoning_traces",
    "explanation",
}


def load_jsonl(path):
    rows = []

    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(f"Blank line found at line {line_number}")

            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                ) from error

            if not isinstance(row, dict):
                raise ValueError(
                    f"Line {line_number} is not a JSON object"
                )

            rows.append(row)

    return rows


def is_valid_ipc_label(label):
    if not isinstance(label, str):
        return False

    match = re.fullmatch(
        r"IPC ([1-9][0-9]{0,2})([A-Z]{0,2})",
        label,
    )

    if not match:
        return False

    return int(match.group(1)) <= 511


def verify_submission(input_path, output_path):
    input_rows = load_jsonl(input_path)
    output_rows = load_jsonl(output_path)

    errors = []

    if len(input_rows) != 57:
        errors.append(
            f"Input contains {len(input_rows)} rows instead of 57"
        )

    if len(output_rows) != len(input_rows):
        errors.append(
            f"Row-count mismatch: input={len(input_rows)}, "
            f"output={len(output_rows)}"
        )

    seen_ids = set()

    for index, (source, prediction) in enumerate(
        zip(input_rows, output_rows),
        start=1,
    ):
        expected_id = source.get("id")
        actual_id = prediction.get("id")

        if set(prediction) != EXPECTED_KEYS:
            missing = EXPECTED_KEYS - set(prediction)
            extra = set(prediction) - EXPECTED_KEYS
            errors.append(
                f"Row {index}: incorrect fields; "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )

        if actual_id != expected_id:
            errors.append(
                f"Row {index}: ID mismatch; "
                f"expected={expected_id!r}, received={actual_id!r}"
            )

        if actual_id in seen_ids:
            errors.append(f"Row {index}: duplicate ID {actual_id!r}")
        seen_ids.add(actual_id)

        fact = prediction.get("fact")

        if fact != source.get("fact"):
            errors.append(
                f"Row {index} ({expected_id}): fact was modified"
            )

        reasoning = prediction.get("reasoning_traces")

        if not isinstance(reasoning, str) or not reasoning.strip():
            errors.append(
                f"Row {index} ({expected_id}): "
                "reasoning_traces is empty or not a string"
            )

        explanation = prediction.get("explanation")

        if not isinstance(explanation, dict) or not explanation:
            errors.append(
                f"Row {index} ({expected_id}): "
                "explanation must be a non-empty object"
            )
            continue

        for sentence, sections in explanation.items():
            if not isinstance(sentence, str) or not sentence.strip():
                errors.append(
                    f"Row {index}: empty explanation sentence"
                )
                continue

            if sentence not in fact:
                errors.append(
                    f"Row {index} ({expected_id}): "
                    f"sentence is not verbatim: {sentence!r}"
                )

            if not isinstance(sections, list) or not sections:
                errors.append(
                    f"Row {index}: sections for {sentence!r} "
                    "must be a non-empty list"
                )
                continue

            if len(sections) != len(set(sections)):
                errors.append(
                    f"Row {index}: duplicate sections for {sentence!r}"
                )

            for section in sections:
                if not is_valid_ipc_label(section):
                    errors.append(
                        f"Row {index} ({expected_id}): "
                        f"invalid IPC label {section!r}"
                    )

    if errors:
        print(f"SUBMISSION INVALID: {len(errors)} error(s)")
        for error in errors:
            print(f"- {error}")
        return False

    print("SUBMISSION VALID")
    print(f"Rows verified: {len(output_rows)}")
    print(f"Unique IDs: {len(seen_ids)}")
    return True


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(
            "Usage: python verify_submission.py "
            "<input.jsonl> <submission.jsonl>"
        )
        raise SystemExit(2)

    valid = verify_submission(sys.argv[1], sys.argv[2])
    raise SystemExit(0 if valid else 1)