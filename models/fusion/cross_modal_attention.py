"""Cross-modal attention for robust multimodal fusion."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CrossModalAttention(nn.Module):
    """Cross-modal attention layer."""
    
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key, value, mask=None, attn_bias=None):
        """
        Args:
            query: (B, S, D)
            key: (B, S, D)
            value: (B, S, D)
            mask: (B, S) - padding mask (True = valid)
            attn_bias: Optional bias for attention
        Returns:
            output: (B, S, D)
            attn_weights: (B, H, S, S)
        """
        B, S, D = query.shape
        H = self.num_heads
        
        # Linear projections
        q = self.q_proj(query).view(B, S, H, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(key).view(B, S, H, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(value).view(B, S, H, self.head_dim).permute(0, 2, 1, 3)
        
        # Attention scores
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        if attn_bias is not None:
            attn = attn + attn_bias
        
        # Apply mask
        if mask is not None:
            # Convert to attention mask (True = mask out)
            attn_mask = ~mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, S)
            attn = attn.masked_fill(attn_mask, float('-inf'))
        
        attn_weights = F.softmax(attn, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        out = torch.matmul(attn_weights, v)  # (B, H, S, D_h)
        out = out.permute(0, 2, 1, 3).contiguous().view(B, S, D)
        out = self.out_proj(out)
        
        return out, attn_weights


class RobustCrossModalFusion(nn.Module):
    """Robust cross-modal fusion with uncertainty weighting."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # FIXED: Access nested config correctly
        model_config = config['model']
        fusion_config = model_config['fusion']
        
        self.num_modalities = 2  # interaction, behavior
        
        # Cross-modal attention layers
        self.interaction_to_behavior = CrossModalAttention(
            model_config['embed_dim'],
            fusion_config['num_heads'],
            fusion_config['dropout']
        )
        
        self.behavior_to_interaction = CrossModalAttention(
            model_config['embed_dim'],
            fusion_config['num_heads'],
            fusion_config['dropout']
        )
        
        # Uncertainty weights (learnable)
        self.log_uncertainty = nn.Parameter(
            torch.zeros(self.num_modalities)
        )
        
        # Fusion gate
        self.fusion_gate = nn.Sequential(
            nn.Linear(model_config['embed_dim'] * 2, model_config['embed_dim']),
            nn.Sigmoid()
        )
        
        # Output projection
        self.output_proj = nn.Linear(model_config['embed_dim'], model_config['embed_dim'])
        
    def forward(self, modality_embs, modality_present):
        """
        Args:
            modality_embs: List of [interaction_emb, behavior_emb], each (B, S, D)
            modality_present: List of bool indicating which modalities are available
        Returns:
            fused: (B, S, D)
            uncertainty: (B, S) - uncertainty estimates
        """
        B, S, D = modality_embs[0].shape
        
        # Cross-modal attention
        if modality_present[0] and modality_present[1]:
            # Both modalities available
            inter_enhanced, _ = self.interaction_to_behavior(
                modality_embs[0], modality_embs[1], modality_embs[1]
            )
            behav_enhanced, _ = self.behavior_to_interaction(
                modality_embs[1], modality_embs[0], modality_embs[0]
            )
            
            # Fusion gate
            gate = self.fusion_gate(
                torch.cat([inter_enhanced, behav_enhanced], dim=-1)
            )
            fused = gate * inter_enhanced + (1 - gate) * behav_enhanced
            
        elif modality_present[0]:
            # Only interaction available
            fused = modality_embs[0]
            
        elif modality_present[1]:
            # Only behavior available
            fused = modality_embs[1]
            
        else:
            # No modalities available (should not happen)
            fused = torch.zeros_like(modality_embs[0])
        
        # Apply uncertainty weighting
        uncertainty_weights = F.softmax(-self.log_uncertainty, dim=0)
        
        # Combine based on modality presence
        if modality_present[0] and modality_present[1]:
            weighted_fused = fused * uncertainty_weights.mean()
        elif modality_present[0]:
            weighted_fused = fused * uncertainty_weights[0]
        else:
            weighted_fused = fused * uncertainty_weights[1]
        
        # Compute uncertainty estimate
        uncertainty = torch.ones(B, S, device=fused.device) * self.log_uncertainty.exp().mean()
        
        output = self.output_proj(weighted_fused)
        
        return output, uncertainty