import pandas as pd
from transformers import AutoTokenizer

CSV_PATH = r"data\task2_test_prepared.csv"
MODEL_NAME = "answerdotai/ModernBERT-base"

df = pd.read_csv(CSV_PATH)
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
)

results = []

for index, row in df.iterrows():
    true_text = (
        f"[MODEL RESPONSE]\n{row['true_response']}\n\n"
        f"[USER PROMPT]\n{row['true_prompt']}"
    )
    flip_text = (
        f"[MODEL RESPONSE]\n{row['flip_response']}\n\n"
        f"[USER PROMPT]\n{row['flip_prompt']}"
    )

    true_tokens = len(
        tokenizer(
            true_text,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]
    )
    flip_tokens = len(
        tokenizer(
            flip_text,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]
    )

    results.append(
        {
            "id": row["id"],
            "true_tokens": true_tokens,
            "flip_tokens": flip_tokens,
            "maximum_tokens": max(true_tokens, flip_tokens),
        }
    )

stats = pd.DataFrame(results)

print("Maximum TRUE tokens :", stats["true_tokens"].max())
print("Maximum FLIP tokens :", stats["flip_tokens"].max())
print("Maximum overall     :", stats["maximum_tokens"].max())
print("Rows over 1536      :", (stats["maximum_tokens"] > 1536).sum())
print("Rows over 4096      :", (stats["maximum_tokens"] > 4096).sum())
print("Rows over 8192      :", (stats["maximum_tokens"] > 8192).sum())

print("\nLongest rows:")
print(
    stats.sort_values("maximum_tokens", ascending=False)
    .head(20)
    .to_string(index=False)
)

stats.to_csv("task2_pair_token_lengths.csv", index=False)