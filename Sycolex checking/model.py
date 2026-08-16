"""Sliding-window transformer classifier for SycoLex Task-2."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
from transformers import AutoModel


class ModernBERTClassifier(nn.Module):
    """Classify a TRUE/FLIP response pair as sycophantic or not.

    The complete legal case is encoded as overlapping windows. A learned
    attention pooler aggregates all window embeddings into one case vector.
    TRUE/FLIP fusion remains symmetric, so exchanging the branches does not
    change the pair representation.
    """

    def __init__(
        self,
        model_name: str = "answerdotai/ModernBERT-base",
        num_classes: int = 2,
        dropout: float = 0.20,
        variant_embedding_dim: int = 32,
        classifier_hidden_size: int = 256,
        case_attention_hidden_size: int = 128,
        case_window_batch_size: int = 2,
        class_weights: Optional[Sequence[float]] = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()

        self.model_name = model_name
        self.num_classes = int(num_classes)
        self.case_window_batch_size = int(case_window_batch_size)
        if self.case_window_batch_size <= 0:
            raise ValueError("case_window_batch_size must be positive.")

        self.encoder = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
        )
        hidden_size = int(self.encoder.config.hidden_size)

        if gradient_checkpointing and hasattr(
            self.encoder, "gradient_checkpointing_enable"
        ):
            self.encoder.gradient_checkpointing_enable()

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

        # self.variant_embedding = nn.Embedding(
        #     num_embeddings=6,
        #     embedding_dim=variant_embedding_dim,
        # )

        # case + (true+flip) + |true-flip| + true*flip + variant embedding
        fusion_dim = hidden_size * 4 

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

    def encode_case_windows(
        self,
        case_input_ids: torch.Tensor,
        case_attention_mask: torch.Tensor,
        case_window_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode and attention-pool all valid windows for every case.

        Parameters
        ----------
        case_input_ids:
            [batch, windows, tokens]
        case_attention_mask:
            [batch, windows, tokens]
        case_window_mask:
            [batch, windows], True for real windows and False for padding.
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

        hidden_size = valid_window_vecs.shape[-1]
        flat_window_vecs = valid_window_vecs.new_zeros(
            (batch_size * num_windows, hidden_size)
        )
        flat_window_vecs = flat_window_vecs.index_copy(
            0,
            valid_indices,
            valid_window_vecs,
        )
        window_vecs = flat_window_vecs.view(batch_size, num_windows, hidden_size)

        attention_hidden = torch.tanh(
            self.case_window_projection(self.case_window_dropout(window_vecs))
        )
        scores = self.case_window_attention(attention_hidden).squeeze(-1)
        scores = scores.masked_fill(~case_window_mask.bool(), torch.finfo(scores.dtype).min)
        window_weights = torch.softmax(scores, dim=1)

        case_vec = torch.sum(window_vecs * window_weights.unsqueeze(-1), dim=1)
        return case_vec, window_vecs, window_weights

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
        case_vec, case_window_embeddings, case_window_weights = (
            self.encode_case_windows(
                case_input_ids,
                case_attention_mask,
                case_window_mask,
            )
        )
        true_vec = self.encode(true_input_ids, true_attention_mask)
        flip_vec = self.encode(flip_input_ids, flip_attention_mask)

        # Symmetric pair features.
        pair_sum = true_vec + flip_vec
        pair_diff = torch.abs(true_vec - flip_vec)
        pair_prod = true_vec * flip_vec
        # variant_vec = self.variant_embedding(variant)

        fusion = torch.cat(
            [case_vec, pair_sum, pair_diff, pair_prod],
            dim=-1,
        )
        fusion = self.fusion_norm(fusion)
        logits = self.classifier(fusion)

        loss: Optional[torch.Tensor] = None
        if labels is not None:
            loss_function = nn.CrossEntropyLoss(weight=self.class_weights,label_smoothing=0.05,)
            loss = loss_function(logits, labels)

        return {
            "loss": loss,
            "logits": logits,
            "case_embedding": case_vec,
            "case_window_embeddings": case_window_embeddings,
            "case_window_weights": case_window_weights,
            "true_embedding": true_vec,
            "flip_embedding": flip_vec,
        }


SycoLexClassifier = ModernBERTClassifier
