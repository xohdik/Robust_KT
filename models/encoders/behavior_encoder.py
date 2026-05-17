"""Behavior encoder with CAUSAL masking for temporal behavior patterns."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BehaviorEncoder(nn.Module):
    """Encode behavioral features with causal masking.
    
    FIXED: Added causal mask so position t can only attend to 0..t,
    preventing future behavior from leaking into current predictions.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        model_config = config['model']
        behavior_config = model_config['behavior']
        
        # Input projection
        self.input_proj = nn.Linear(
            behavior_config['input_dim'],
            behavior_config['hidden_dim']
        )
        
        # Missing modality token (learnable)
        self.mask_token = nn.Parameter(
            torch.randn(1, 1, behavior_config['hidden_dim']) * 0.1
        )
        
        # Transformer encoder for temporal behavior patterns
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=behavior_config['hidden_dim'],
            nhead=4,
            dim_feedforward=behavior_config['hidden_dim'] * 2,
            dropout=model_config['dropout'],
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=behavior_config['num_layers']
        )
        
        # Output projection to model embed_dim
        self.output_proj = nn.Linear(
            behavior_config['hidden_dim'],
            model_config['embed_dim']
        )
        
        # Layer norm
        self.norm = nn.LayerNorm(behavior_config['hidden_dim'])
        
    def forward(self, behavior_features, mask=None, behavior_mask=None):
        """
        Args:
            behavior_features: (batch_size, seq_len, input_dim)
            mask: (batch_size, seq_len) - padding mask
            behavior_mask: (batch_size, seq_len, input_dim) - which features are available
        Returns:
            behavior_emb: (batch_size, seq_len, embed_dim)
        """
        batch_size, seq_len, _ = behavior_features.shape
        device = behavior_features.device
        
        # Handle missing features
        if behavior_mask is not None:
            behavior_features = behavior_features * behavior_mask.float()
        
        # Project to hidden dim
        hidden = self.input_proj(behavior_features)
        
        # Apply mask token for completely missing time steps
        if mask is not None:
            missing_steps = ~mask
            hidden = hidden * mask.unsqueeze(-1).float()
            mask_token = self.mask_token.expand(batch_size, seq_len, -1)
            hidden = hidden + mask_token * missing_steps.unsqueeze(-1).float()
        
        # CAUSAL MASK: position t can only attend to positions 0..t
        # True = blocked, so upper triangle (above diagonal) is True
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device), diagonal=1
        ).bool()
        
        # Padding mask
        padding_mask = ~mask if mask is not None else None
        
        # Apply transformer with CAUSAL mask
        hidden = self.transformer(
            hidden,
            mask=causal_mask,
            src_key_padding_mask=padding_mask
        )
        
        # Normalize and project
        hidden = self.norm(hidden)
        behavior_emb = self.output_proj(hidden)
        
        return behavior_emb