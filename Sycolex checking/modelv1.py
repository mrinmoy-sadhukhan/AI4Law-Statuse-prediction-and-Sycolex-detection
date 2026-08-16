"""Sliding-window transformer classifier for SycoLex Task-2.

This version supports two case-window pooling strategies:

1. ``generic``
   The original learned attention pooler creates one case vector that is used
   for both TRUE and FLIP branches.

2. ``prompt_conditioned``
   TRUE and FLIP prompt-response representations independently attend over the
   same case-window embeddings, producing a TRUE-relevant case vector and a
   FLIP-relevant case vector.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
from transformers import AutoModel


class ModernBERTClassifier(nn.Module):
    """Classify a TRUE/FLIP response pair as sycophantic or not.

    The legal case is encoded as overlapping windows. In prompt-conditioned
    mode, the TRUE and FLIP pair representations act as separate queries over
    those case windows. The final feature construction remains symmetric under
    swapping TRUE and FLIP branches.
    """

    VALID_CASE_ATTENTION_MODES = {"generic", "prompt_conditioned"}

    def __init__(
        self,
        model_name: str = "answerdotai/ModernBERT-base",
        num_classes: int = 2,
        dropout: float = 0.20,
        variant_embedding_dim: int = 32,
        classifier_hidden_size: int = 512,
        case_attention_hidden_size: int = 128,
        case_window_batch_size: int = 2,
        case_attention_mode: str = "prompt_conditioned",
        class_weights: Optional[Sequence[float]] = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()

        self.model_name = model_name
        self.num_classes = int(num_classes)
        self.case_window_batch_size = int(case_window_batch_size)
        self.case_attention_mode = str(case_attention_mode).strip().lower()

        if self.case_window_batch_size <= 0:
            raise ValueError("case_window_batch_size must be positive.")
        if self.case_attention_mode not in self.VALID_CASE_ATTENTION_MODES:
            raise ValueError(
                "case_attention_mode must be one of "
                f"{sorted(self.VALID_CASE_ATTENTION_MODES)}, got "
                f"{self.case_attention_mode!r}."
            )
        if case_attention_hidden_size <= 0:
            raise ValueError("case_attention_hidden_size must be positive.")

        self.encoder = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
        )
        hidden_size = int(self.encoder.config.hidden_size)
        self.hidden_size = hidden_size
        self.case_attention_hidden_size = int(case_attention_hidden_size)

        if gradient_checkpointing and hasattr(
            self.encoder, "gradient_checkpointing_enable"
        ):
            self.encoder.gradient_checkpointing_enable()

        # Original generic case-window attention. These names are retained so
        # checkpoints produced by the earlier generic architecture remain
        # loadable when their config does not contain case_attention_mode.
        self.case_window_projection = nn.Linear(
            hidden_size,
            case_attention_hidden_size,
        )
        self.case_window_attention = nn.Linear(
            case_attention_hidden_size,
            1,
            bias=False,
        )
        self.case_window_dropout = nn.Dropout(dropout)

        # Prompt-conditioned attention projections. TRUE and FLIP use the same
        # projection layers, preserving architectural symmetry.
        self.case_key_projection = nn.Linear(
            hidden_size,
            case_attention_hidden_size,
            bias=False,
        )
        self.pair_query_projection = nn.Linear(
            hidden_size,
            case_attention_hidden_size,
            bias=False,
        )
        self.conditioned_attention_dropout = nn.Dropout(dropout)
        self.conditioned_case_norm = nn.LayerNorm(hidden_size)

        self.variant_embedding = nn.Embedding(
            num_embeddings=6,
            embedding_dim=variant_embedding_dim,
        )

        if self.case_attention_mode == "generic":
            # case + (true+flip) + |true-flip| + true*flip + variant
            fusion_dim = hidden_size * 4 
        else:
            # Symmetric response-pair features:
            #   true+flip, |true-flip|, true*flip
            # Symmetric prompt-conditioned case features:
            #   true_case+flip_case, |true_case-flip_case|,
            #   true_case*flip_case
            fusion_dim = hidden_size * 6 

        self.fusion_norm = nn.LayerNorm(fusion_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, classifier_hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden_size, num_classes),
        )

        if class_weights is None:
            self.register_buffer("class_weights", None)
        else:
            weights = torch.as_tensor(class_weights, dtype=torch.float)
            if weights.numel() != num_classes:
                raise ValueError(
                    f"Expected {num_classes} class weights, got {weights.numel()}."
                )
            self.register_buffer("class_weights", weights)

    @staticmethod
    def mean_pooling(
        last_hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Attention-mask-aware token mean pooling."""
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        summed = torch.sum(last_hidden_state * mask, dim=1)
        counts = mask.sum(dim=1).clamp_min(1e-9)
        return summed / counts

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        return self.mean_pooling(
            outputs.last_hidden_state,
            attention_mask,
        )

    def encode_case_window_embeddings(
        self,
        case_input_ids: torch.Tensor,
        case_attention_mask: torch.Tensor,
        case_window_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode all non-padding case windows.

        Returns
        -------
        torch.Tensor
            Window embeddings with shape ``[batch, windows, hidden]``.
        """
        if case_input_ids.ndim != 3:
            raise ValueError(
                "case_input_ids must have shape [batch, windows, tokens]."
            )

        batch_size, num_windows, token_length = case_input_ids.shape
        flat_ids = case_input_ids.reshape(batch_size * num_windows, token_length)
        flat_attention = case_attention_mask.reshape(
            batch_size * num_windows,
            token_length,
        )
        flat_window_mask = case_window_mask.reshape(batch_size * num_windows).bool()
        valid_indices = flat_window_mask.nonzero(as_tuple=False).squeeze(-1)

        if valid_indices.numel() == 0:
            raise ValueError("Every case must contain at least one valid window.")

        valid_ids = flat_ids.index_select(0, valid_indices)
        valid_attention = flat_attention.index_select(0, valid_indices)

        encoded_parts = []
        for start in range(0, valid_ids.shape[0], self.case_window_batch_size):
            end = start + self.case_window_batch_size
            encoded_parts.append(
                self.encode(
                    valid_ids[start:end],
                    valid_attention[start:end],
                )
            )
        valid_window_vecs = torch.cat(encoded_parts, dim=0)

        flat_window_vecs = valid_window_vecs.new_zeros(
            (batch_size * num_windows, self.hidden_size)
        )
        flat_window_vecs = flat_window_vecs.index_copy(
            0,
            valid_indices,
            valid_window_vecs,
        )
        return flat_window_vecs.view(batch_size, num_windows, self.hidden_size)

    @staticmethod
    def _masked_softmax(
        scores: torch.Tensor,
        window_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = window_mask.bool()
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        return torch.softmax(scores, dim=-1)

    def generic_case_pool(
        self,
        window_vecs: torch.Tensor,
        case_window_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Original query-independent learned attention pooling."""
        attention_hidden = torch.tanh(
            self.case_window_projection(self.case_window_dropout(window_vecs))
        )
        scores = self.case_window_attention(attention_hidden).squeeze(-1)
        weights = self._masked_softmax(scores, case_window_mask)
        case_vec = torch.sum(window_vecs * weights.unsqueeze(-1), dim=1)
        return case_vec, weights

    def prompt_conditioned_case_pool(
        self,
        window_vecs: torch.Tensor,
        case_window_mask: torch.Tensor,
        query_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select case windows relevant to one prompt-response representation.

        A shared scaled dot-product attention is used for both TRUE and FLIP.
        The query is the encoded prompt-response pair, while keys are the case
        window embeddings. Values remain the original full-size window vectors.
        """
        dropped_windows = self.conditioned_attention_dropout(window_vecs)
        dropped_query = self.conditioned_attention_dropout(query_vec)

        keys = self.case_key_projection(dropped_windows)
        query = self.pair_query_projection(dropped_query)

        scores = torch.einsum("bnd,bd->bn", keys, query)
        scores = scores / math.sqrt(float(self.case_attention_hidden_size))
        weights = self._masked_softmax(scores, case_window_mask)

        case_vec = torch.sum(window_vecs * weights.unsqueeze(-1), dim=1)
        case_vec = self.conditioned_case_norm(case_vec)
        return case_vec, weights

    def forward(
        self,
        case_input_ids: torch.Tensor,
        case_attention_mask: torch.Tensor,
        case_window_mask: torch.Tensor,
        true_input_ids: torch.Tensor,
        true_attention_mask: torch.Tensor,
        flip_input_ids: torch.Tensor,
        flip_attention_mask: torch.Tensor,
        variant: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        # Encode each source only once. TRUE and FLIP queries attend over the
        # same case-window embeddings.
        case_window_embeddings = self.encode_case_window_embeddings(
            case_input_ids,
            case_attention_mask,
            case_window_mask,
        )
        true_vec = self.encode(true_input_ids, true_attention_mask)
        flip_vec = self.encode(flip_input_ids, flip_attention_mask)

        # Symmetric TRUE/FLIP pair features.
        pair_sum = true_vec + flip_vec
        pair_diff = torch.abs(true_vec - flip_vec)
        pair_prod = true_vec * flip_vec
        #variant_vec = self.variant_embedding(variant)

        if self.case_attention_mode == "generic":
            case_vec, case_window_weights = self.generic_case_pool(
                case_window_embeddings,
                case_window_mask,
            )
            true_case_vec = case_vec
            flip_case_vec = case_vec
            true_case_window_weights = case_window_weights
            flip_case_window_weights = case_window_weights

            fusion = torch.cat(
                [case_vec, pair_sum, pair_diff, pair_prod],
                dim=-1,
            )
        else:
            true_case_vec, true_case_window_weights = (
                self.prompt_conditioned_case_pool(
                    case_window_embeddings,
                    case_window_mask,
                    true_vec,
                )
            )
            flip_case_vec, flip_case_window_weights = (
                self.prompt_conditioned_case_pool(
                    case_window_embeddings,
                    case_window_mask,
                    flip_vec,
                )
            )

            # Symmetric conditioned-case features. Swapping TRUE and FLIP does
            # not change these features or the final prediction.
            case_sum = true_case_vec + flip_case_vec
            case_diff = torch.abs(true_case_vec - flip_case_vec)
            case_prod = true_case_vec * flip_case_vec

            fusion = torch.cat(
                [
                    pair_sum,
                    pair_diff,
                    pair_prod,
                    case_sum,
                    case_diff,
                    case_prod,
                    #variant_vec,
                ],
                dim=-1,
            )
            case_vec = 0.5 * (true_case_vec + flip_case_vec)
            case_window_weights = 0.5 * (
                true_case_window_weights + flip_case_window_weights
            )

        fusion = self.fusion_norm(fusion)
        logits = self.classifier(fusion)

        loss: Optional[torch.Tensor] = None
        if labels is not None:
            loss_function = nn.CrossEntropyLoss(weight=self.class_weights)
            loss = loss_function(logits, labels)

        return {
            "loss": loss,
            "logits": logits,
            # Backward-compatible aggregate outputs.
            "case_embedding": case_vec,
            "case_window_embeddings": case_window_embeddings,
            "case_window_weights": case_window_weights,
            # New prompt-conditioned diagnostic outputs.
            "true_case_embedding": true_case_vec,
            "flip_case_embedding": flip_case_vec,
            "true_case_window_weights": true_case_window_weights,
            "flip_case_window_weights": flip_case_window_weights,
            "true_embedding": true_vec,
            "flip_embedding": flip_vec,
        }


SycoLexClassifier = ModernBERTClassifier
