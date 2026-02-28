"""Behavior encoder for multimodal behavioral features."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BehaviorEncoder(nn.Module):
    """Encode behavioral features with missing data handling."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # FIXED: Access nested config correctly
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
        
        # Output projection
        self.output_proj = nn.Linear(
            behavior_config['hidden_dim'],
            behavior_config['output_dim']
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
            behavior_emb: (batch_size, seq_len, output_dim)
        """
        batch_size, seq_len, _ = behavior_features.shape
        
        # Handle missing features
        if behavior_mask is not None:
            # Replace missing features with mask token after projection
            behavior_features = behavior_features * behavior_mask.float()
        
        # Project to hidden dim
        hidden = self.input_proj(behavior_features)
        
        # Apply mask token for completely missing time steps
        if mask is not None:
            # For positions with no behavioral data, use mask token
            missing_steps = ~mask
            hidden = hidden * mask.unsqueeze(-1).float()
            
            # Add mask token to missing steps (after projection)
            mask_token = self.mask_token.expand(batch_size, seq_len, -1)
            hidden = hidden + mask_token * missing_steps.unsqueeze(-1).float()
        
        # Apply transformer
        if mask is not None:
            # Create attention mask (True = mask out)
            attention_mask = ~mask
            hidden = self.transformer(
                hidden,
                src_key_padding_mask=attention_mask
            )
        else:
            hidden = self.transformer(hidden)
        
        # Normalize
        hidden = self.norm(hidden)
        
        # Project to output dimension
        behavior_emb = self.output_proj(hidden)
        
        return behavior_emb