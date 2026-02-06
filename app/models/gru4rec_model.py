# app/models/gru4rec_model.py
"""GRU4Rec neural network model."""

import torch
import torch.nn as nn


class GRU4Rec(nn.Module):
    """GRU4Rec model for session-based recommendations.
    
    Architecture: emb_dim=128, hidden_dim=128, dropout=0.2
    (must match training configuration)
    """
    
    def __init__(
        self, 
        n_items: int, 
        emb_dim: int = 128, 
        hidden_dim: int = 128, 
        pad_idx: int = 0, 
        dropout: float = 0.2
    ):
        super().__init__()
        self.item_emb = nn.Embedding(n_items, emb_dim, padding_idx=pad_idx)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(input_size=emb_dim, hidden_size=hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, n_items)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input token indices (batch_size, seq_len)
            lengths: Actual sequence lengths for padding
            
        Returns:
            Logits over items (batch_size, n_items)
        """
        emb = self.drop(self.item_emb(x))
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h = self.gru(packed)
        h = self.drop(h.squeeze(0))
        logits = self.out(h)
        return logits
