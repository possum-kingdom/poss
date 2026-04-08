"""
Text conditioning — encodes user prompts into embeddings for the DiT.

From the paper (Section 3.4):
  - Frozen T5 text encoder for sequence embeddings (cross-attention)
  - CLIP text encoder for pooled embeddings (AdaLN conditioning)
  - DALL-E 3 style re-captioning: train a video captioner, generate detailed
    captions for all training data, fine-tune on (video, detailed_caption) pairs
  - GPT-4V prompt extension at inference to align short user prompts with
    the detailed caption distribution from training

We use HuggingFace transformers for both T5 and CLIP encoders, kept frozen
during DiT training.
"""

import torch
import torch.nn as nn


class T5TextEncoder(nn.Module):
    """Frozen T5 encoder for sequence-level text embeddings.

    Used for cross-attention in DiT blocks. T5-XXL gives 4096-dim embeddings,
    but we default to T5-Base (768-dim) for development.
    """

    def __init__(self, model_name: str = "google/t5-v1_1-base", max_length: int = 256):
        super().__init__()
        from transformers import T5EncoderModel, T5Tokenizer

        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.encoder = T5EncoderModel.from_pretrained(model_name)
        self.max_length = max_length
        self.output_dim = self.encoder.config.d_model

        # Freeze
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, text_list):
        """
        Args:
            text_list: list of strings

        Returns:
            hidden_states: (B, seq_len, D) — T5 encoder outputs
            mask: (B, seq_len) — attention mask
        """
        tokens = self.tokenizer(
            text_list,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokens.input_ids.to(self.encoder.device)
        attention_mask = tokens.attention_mask.to(self.encoder.device)

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state, attention_mask


class CLIPTextEncoder(nn.Module):
    """Frozen CLIP text encoder for pooled text embeddings.

    Used for AdaLN conditioning (timestep + pooled text -> modulation params).
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        super().__init__()
        from transformers import CLIPTextModel, CLIPTokenizer

        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.encoder = CLIPTextModel.from_pretrained(model_name)
        self.output_dim = self.encoder.config.hidden_size

        # Freeze
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, text_list):
        """
        Args:
            text_list: list of strings

        Returns:
            pooled: (B, D) — pooled CLIP text embedding
            hidden_states: (B, seq_len, D) — full sequence (not typically used)
        """
        tokens = self.tokenizer(
            text_list,
            max_length=77,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokens.input_ids.to(self.encoder.device)
        attention_mask = tokens.attention_mask.to(self.encoder.device)

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.pooler_output, outputs.last_hidden_state


class TextConditioner(nn.Module):
    """Unified text conditioning module.

    Combines T5 (sequence) + CLIP (pooled) encoders, with projection layers
    to match the DiT's hidden dimension.

    For training: both encoders are frozen; only projection layers are trained.
    """

    def __init__(
        self,
        t5_model: str = "google/t5-v1_1-base",
        clip_model: str = "openai/clip-vit-base-patch32",
        hidden_dim: int = 1024,
        max_length: int = 256,
    ):
        super().__init__()
        self.t5 = T5TextEncoder(t5_model, max_length)
        self.clip = CLIPTextEncoder(clip_model)

        # Project T5 output to DiT context dimension
        self.t5_proj = nn.Linear(self.t5.output_dim, hidden_dim)
        # Project CLIP pooled to DiT conditioning dimension
        self.clip_proj = nn.Linear(self.clip.output_dim, hidden_dim)

        self.context_dim = hidden_dim

    def forward(self, text_list):
        """
        Args:
            text_list: list of prompt strings

        Returns:
            context: (B, seq_len, hidden_dim) — for cross-attention
            context_pooled: (B, hidden_dim) — for AdaLN conditioning
        """
        # T5 sequence embeddings
        t5_hidden, t5_mask = self.t5(text_list)
        context = self.t5_proj(t5_hidden)

        # CLIP pooled embedding
        clip_pooled, _ = self.clip(text_list)
        context_pooled = self.clip_proj(clip_pooled)

        return context, context_pooled


class NullConditioner(nn.Module):
    """Null/unconditional conditioner for classifier-free guidance.

    During training with CFG, a fraction of examples use null conditioning
    (zeros) instead of real text. At inference, both conditional and
    unconditional predictions are combined.
    """

    def __init__(self, hidden_dim: int, seq_len: int = 256):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len

    def forward(self, batch_size, device):
        context = torch.zeros(batch_size, self.seq_len, self.hidden_dim, device=device)
        context_pooled = torch.zeros(batch_size, self.hidden_dim, device=device)
        return context, context_pooled
