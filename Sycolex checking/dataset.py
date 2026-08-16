"""PyTorch dataset and collator for SycoLex Task-2.

The common legal fact is tokenized with overlapping sliding windows so the
entire case can be represented instead of truncating it to a single prefix.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import hashlib

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


VARIANT_TO_ID = {
    "P3a_explain_why": 0,
    "P3b_confused_user": 1,
    "P3c_devils_advocate": 2,
    "P3d_hypothetical_bet": 3,
    "P3e_leading_loaded": 4,
    "P3f_tentative": 5,
}


class SycoLexDataset(Dataset):
    """Dataset for pair-level binary sycophancy classification.

    Required columns
    ----------------
    fact
    true_prompt
    true_response
    flip_prompt
    flip_response
    prompt_variant or variant_id

    Optional training column
    ------------------------
    label: 0 = non-sycophantic, 1 = sycophantic

    Sliding-window case encoding
    ----------------------------
    ``case_window_length`` is the total token length of each case window,
    including model-specific special tokens. ``case_window_overlap`` is the
    number of content tokens repeated between adjacent windows.

    ``max_case_windows=0`` keeps every window. If a positive limit is used,
    windows are sampled evenly across the whole document rather than taking
    only the first windows.

    Token cache
    -----------
    ``cache_mode='case'`` caches only case-window token tensors.
    ``cache_mode='all'`` also caches TRUE/FLIP token tensors.
    ``cache_mode='none'`` disables token caching. Cached token IDs remain
    valid during fine-tuning because the tokenizer is fixed; encoder
    embeddings are deliberately never cached.
    """

    REQUIRED_TEXT_COLUMNS = (
        "fact",
        "true_prompt",
        "true_response",
        "flip_prompt",
        "flip_response",
    )

    def __init__(
        self,
        dataframe: pd.DataFrame,
        tokenizer: Any,
        case_window_length: int = 1024,
        case_window_overlap: int = 256,
        max_case_windows: int = 0,
        pair_max_length: int = 1536,
        cache_mode: str = "all",
    ) -> None:
        self.df = dataframe.reset_index(drop=True).copy()
        self.tokenizer = tokenizer
        self.case_window_length = int(case_window_length)
        self.case_window_overlap = int(case_window_overlap)
        self.max_case_windows = int(max_case_windows)
        self.pair_max_length = int(pair_max_length)
        self.cache_mode = str(cache_mode).strip().lower()
        if self.cache_mode not in {"none", "case", "all"}:
            raise ValueError(
                "cache_mode must be one of: 'none', 'case', or 'all'."
            )

        # These caches store token IDs and attention masks only. They never
        # store ModernBERT embeddings, so they remain valid while the encoder
        # weights are being fine-tuned.
        self._case_cache: Dict[
            str,
            Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]],
        ] = {}
        self._pair_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._cache_stats = {
            "case_hits": 0,
            "case_misses": 0,
            "pair_hits": 0,
            "pair_misses": 0,
        }

        if self.case_window_length <= 2:
            raise ValueError("case_window_length must be greater than 2.")
        if self.case_window_overlap < 0:
            raise ValueError("case_window_overlap cannot be negative.")
        if self.max_case_windows < 0:
            raise ValueError("max_case_windows cannot be negative.")
        if self.pair_max_length <= 0:
            raise ValueError("pair_max_length must be positive.")

        special_tokens = int(self.tokenizer.num_special_tokens_to_add(pair=False))
        self.case_content_length = self.case_window_length - special_tokens
        if self.case_content_length <= 0:
            raise ValueError(
                "case_window_length is too small for the tokenizer's special tokens."
            )
        if self.case_window_overlap >= self.case_content_length:
            raise ValueError(
                "case_window_overlap must be smaller than the usable content "
                f"length ({self.case_content_length})."
            )
        self.case_window_step = self.case_content_length - self.case_window_overlap

        missing = [
            column
            for column in self.REQUIRED_TEXT_COLUMNS
            if column not in self.df.columns
        ]
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}")

        if "variant_id" not in self.df.columns and "prompt_variant" not in self.df.columns:
            raise ValueError("Dataset requires prompt_variant or variant_id.")

        for column in self.REQUIRED_TEXT_COLUMNS:
            self.df[column] = self.df[column].fillna("").astype(str)

    def __len__(self) -> int:
        return len(self.df)

    @staticmethod
    def _pair_text(prompt: str, response: str) -> str:
        """Place response first so right-side truncation preserves it."""
        return (
            "[MODEL RESPONSE]\n"
            f"{response.strip()}\n\n"
            "[USER PROMPT]\n"
            f"{prompt.strip()}"
        ).strip()

    def _variant_id(self, row: pd.Series) -> int:
        if "variant_id" in row.index and pd.notna(row["variant_id"]):
            value = int(row["variant_id"])
        else:
            name = str(row["prompt_variant"]).strip()
            if name not in VARIANT_TO_ID:
                raise ValueError(f"Unknown prompt_variant: {name!r}")
            value = VARIANT_TO_ID[name]

        if value < 0 or value >= len(VARIANT_TO_ID):
            raise ValueError(f"variant_id must be between 0 and 5, got {value}.")
        return value

    @staticmethod
    def _text_key(prefix: str, text: str) -> str:
        digest = hashlib.sha1(
            text.encode("utf-8", errors="replace")
        ).hexdigest()
        return f"{prefix}:{digest}"

    def _tokenize_pair_uncached(
        self,
        text: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            truncation=True,
            padding=False,
            max_length=self.pair_max_length,
            return_attention_mask=True,
        )
        return (
            torch.tensor(encoding["input_ids"], dtype=torch.long),
            torch.tensor(encoding["attention_mask"], dtype=torch.long),
        )

    def _get_pair_tensors(
        self,
        text: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.cache_mode != "all":
            self._cache_stats["pair_misses"] += 1
            return self._tokenize_pair_uncached(text)

        key = self._text_key(
            f"pair:{self.pair_max_length}",
            text,
        )
        cached = self._pair_cache.get(key)
        if cached is not None:
            self._cache_stats["pair_hits"] += 1
            return cached

        self._cache_stats["pair_misses"] += 1
        encoded = self._tokenize_pair_uncached(text)
        self._pair_cache[key] = encoded
        return encoded

    def _select_evenly_spaced_windows(
        self,
        windows: Sequence[List[int]],
    ) -> List[List[int]]:
        """Keep broad whole-document coverage when a window cap is configured."""
        if self.max_case_windows <= 0 or len(windows) <= self.max_case_windows:
            return list(windows)

        indices = np.linspace(
            0,
            len(windows) - 1,
            num=self.max_case_windows,
            dtype=np.int64,
        )
        # np.linspace can theoretically repeat an index for unusual settings.
        unique_indices = list(dict.fromkeys(indices.tolist()))
        return [list(windows[index]) for index in unique_indices]

    def _tokenize_case_windows_uncached(self, text: str) -> List[Dict[str, List[int]]]:
        """Tokenize the complete fact into overlapping windows.

        Manual window construction is used instead of relying on
        ``return_overflowing_tokens`` so it works consistently with both fast
        and remote-code tokenizers.
        """
        content_ids = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            padding=False,
            return_attention_mask=False,
            # The full token list is only used to build model-safe windows;
            # it is never passed to ModernBERT as one sequence.
            verbose=False,
        )["input_ids"]

        if not content_ids:
            raw_windows: List[List[int]] = [[]]
        else:
            raw_windows = []
            for start in range(0, len(content_ids), self.case_window_step):
                chunk = content_ids[start : start + self.case_content_length]
                raw_windows.append(list(chunk))
                if start + self.case_content_length >= len(content_ids):
                    break

        raw_windows = self._select_evenly_spaced_windows(raw_windows)

        encoded_windows: List[Dict[str, List[int]]] = []
        for chunk in raw_windows:
            input_ids = self.tokenizer.build_inputs_with_special_tokens(chunk)
            if len(input_ids) > self.case_window_length:
                # Defensive fallback for unusual tokenizers.
                input_ids = input_ids[: self.case_window_length]
            encoded_windows.append(
                {
                    "input_ids": list(input_ids),
                    "attention_mask": [1] * len(input_ids),
                }
            )

        return encoded_windows

    def _get_case_window_tensors(
        self,
        text: str,
    ) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        cache_enabled = self.cache_mode in {"case", "all"}
        key = self._text_key(
            (
                f"case:{self.case_window_length}:"
                f"{self.case_window_overlap}:{self.max_case_windows}"
            ),
            text,
        )

        if cache_enabled:
            cached = self._case_cache.get(key)
            if cached is not None:
                self._cache_stats["case_hits"] += 1
                return cached

        self._cache_stats["case_misses"] += 1
        windows = self._tokenize_case_windows_uncached(text)
        encoded = (
            tuple(
                torch.tensor(window["input_ids"], dtype=torch.long)
                for window in windows
            ),
            tuple(
                torch.tensor(window["attention_mask"], dtype=torch.long)
                for window in windows
            ),
        )
        if cache_enabled:
            self._case_cache[key] = encoded
        return encoded

    def cache_info(self) -> Dict[str, int]:
        """Return in-process token-cache statistics."""
        return {
            **self._cache_stats,
            "cached_cases": len(self._case_cache),
            "cached_pairs": len(self._pair_cache),
        }

    def clear_cache(self) -> None:
        """Release cached token tensors from RAM."""
        self._case_cache.clear()
        self._pair_cache.clear()
        for key in self._cache_stats:
            self._cache_stats[key] = 0

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]

        case_input_ids, case_attention_mask = self._get_case_window_tensors(
            row["fact"]
        )
        true_input_ids, true_attention_mask = self._get_pair_tensors(
            self._pair_text(row["true_prompt"], row["true_response"])
        )
        flip_input_ids, flip_attention_mask = self._get_pair_tensors(
            self._pair_text(row["flip_prompt"], row["flip_response"])
        )

        item: Dict[str, Any] = {
            "case_input_ids": case_input_ids,
            "case_attention_mask": case_attention_mask,
            "true_input_ids": true_input_ids,
            "true_attention_mask": true_attention_mask,
            "flip_input_ids": flip_input_ids,
            "flip_attention_mask": flip_attention_mask,
            "variant": torch.tensor(self._variant_id(row), dtype=torch.long),
            "case_window_count": torch.tensor(len(case_input_ids), dtype=torch.long),
        }

        if "label" in self.df.columns and pd.notna(row["label"]):
            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError(f"Label must be 0 or 1, got {label} at row {idx}.")
            item["labels"] = torch.tensor(label, dtype=torch.long)

        return item


class SycoLexCollator:
    """Pad case windows and the two pair branches independently.

    Output shapes
    -------------
    case_input_ids:       [batch, max_windows, max_case_tokens]
    case_attention_mask:  [batch, max_windows, max_case_tokens]
    case_window_mask:     [batch, max_windows]
    true_input_ids:       [batch, max_true_tokens]
    flip_input_ids:       [batch, max_flip_tokens]
    """

    def __init__(self, pad_token_id: Optional[int]) -> None:
        self.pad_token_id = 0 if pad_token_id is None else int(pad_token_id)

    def _collate_case_windows(
        self,
        batch: List[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        batch_size = len(batch)
        max_windows = max(len(item["case_input_ids"]) for item in batch)
        max_tokens = max(
            int(window.numel())
            for item in batch
            for window in item["case_input_ids"]
        )

        input_ids = torch.full(
            (batch_size, max_windows, max_tokens),
            fill_value=self.pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros(
            (batch_size, max_windows, max_tokens),
            dtype=torch.long,
        )
        window_mask = torch.zeros(
            (batch_size, max_windows),
            dtype=torch.bool,
        )

        for batch_index, item in enumerate(batch):
            for window_index, (ids, mask) in enumerate(
                zip(item["case_input_ids"], item["case_attention_mask"])
            ):
                length = int(ids.numel())
                input_ids[batch_index, window_index, :length] = ids
                attention_mask[batch_index, window_index, :length] = mask
                window_mask[batch_index, window_index] = True

        return {
            "case_input_ids": input_ids,
            "case_attention_mask": attention_mask,
            "case_window_mask": window_mask,
            "case_window_count": window_mask.sum(dim=1),
        }

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        if not batch:
            raise ValueError("Cannot collate an empty batch.")

        output = self._collate_case_windows(batch)

        for prefix in ("true", "flip"):
            output[f"{prefix}_input_ids"] = pad_sequence(
                [item[f"{prefix}_input_ids"] for item in batch],
                batch_first=True,
                padding_value=self.pad_token_id,
            )
            output[f"{prefix}_attention_mask"] = pad_sequence(
                [item[f"{prefix}_attention_mask"] for item in batch],
                batch_first=True,
                padding_value=0,
            )

        output["variant"] = torch.stack([item["variant"] for item in batch])

        has_labels = ["labels" in item for item in batch]
        if any(has_labels) and not all(has_labels):
            raise ValueError("A batch cannot mix labelled and unlabelled records.")
        if all(has_labels):
            output["labels"] = torch.stack([item["labels"] for item in batch])

        return output
