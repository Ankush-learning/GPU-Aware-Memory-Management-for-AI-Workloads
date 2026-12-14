"""Small causal Transformer language model for CUDA memory benchmarks."""

import math
import torch
import torch.nn as nn


class SmallTransformerLM(nn.Module):
    """Decoder-style causal Transformer LM using PyTorch TransformerEncoder layers."""

    def __init__(
        self,
        vocab_size: int = 8192,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")

        pos = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)
        x = (self.token_emb(input_ids) * math.sqrt(self.d_model)) + self.pos_emb(pos)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=input_ids.device)
        x = self.blocks(x, mask=causal_mask, is_causal=True)
        x = self.norm(x)
        return self.lm_head(x)


def build_transformer(
    vocab_size: int = 8192,
    d_model: int = 256,
    nhead: int = 8,
    num_layers: int = 4,
    dim_feedforward: int = 1024,
    max_seq_len: int = 512,
    device: str = "cuda",
) -> SmallTransformerLM:
    return SmallTransformerLM(
        vocab_size=vocab_size,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        max_seq_len=max_seq_len,
    ).to(device)


def make_synthetic_sequence_batch(
    batch_size: int,
    seq_len: int = 128,
    vocab_size: int = 8192,
    seed: int = 42,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen, dtype=torch.long)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen, dtype=torch.long)
    return tokens.to(device), targets.to(device)
