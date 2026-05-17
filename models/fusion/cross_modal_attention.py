"""Cross-modal fusion — per-position gated fusion (no cross-timestep leakage).

FIXED: Replaced bidirectional cross-modal attention with per-position gated fusion.
The original CrossModalAttention allowed position t to attend to ALL positions of the
other modality, leaking future information. The new design fuses modalities independently
at each timestep, preserving causality.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RobustCrossModalFusion(nn.Module):
    """Per-position cross-modal fusion with uncertainty weighting.
    
    Fuses interaction and behavior modalities at each timestep independently.
    No cross-timestep attention = no temporal leakage.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        model_config = config['model']
        fusion_config = model_config['fusion']
        
        self.num_modalities = 2
        embed_dim = model_config['embed_dim']
        
        # Per-position cross-modal interaction (MLP-based, not attention across time)
        self.interaction_transform = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Dropout(fusion_config['dropout']),
        )
        
        self.behavior_transform = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Dropout(fusion_config['dropout']),
        )
        
        # Uncertainty weights (learnable)
        self.log_uncertainty = nn.Parameter(torch.zeros(self.num_modalities))
        
        # Fusion gate: decides how much of each modality to use per position
        self.fusion_gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid()
        )
        
        # Output projection
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, modality_embs, modality_present):
        """
        Per-position fusion — no cross-timestep information flow.
        
        Args:
            modality_embs: List of [interaction_emb, behavior_emb], each (B, S, D)
            modality_present: List of bool
        Returns:
            fused: (B, S, D)
            uncertainty: (B, S)
        """
        B, S, D = modality_embs[0].shape
        
        if modality_present[0] and modality_present[1]:
            inter_emb = modality_embs[0]  # (B, S, D)
            behav_emb = modality_embs[1]  # (B, S, D)
            
            # Per-position cross-modal context (concat at each timestep)
            combined = torch.cat([inter_emb, behav_emb], dim=-1)  # (B, S, 2D)
            
            inter_enhanced = self.interaction_transform(combined)  # (B, S, D)
            behav_enhanced = self.behavior_transform(combined)     # (B, S, D)
            
            # Gated fusion at each position
            gate = self.fusion_gate(
                torch.cat([inter_enhanced, behav_enhanced], dim=-1)
            )  # (B, S, D)
            
            fused = gate * inter_enhanced + (1 - gate) * behav_enhanced
            
        elif modality_present[0]:
            fused = modality_embs[0]
        elif modality_present[1]:
            fused = modality_embs[1]
        else:
            fused = torch.zeros_like(modality_embs[0])
        
        # Uncertainty weighting
        uncertainty_weights = F.softmax(-self.log_uncertainty, dim=0)
        
        if modality_present[0] and modality_present[1]:
            weighted_fused = fused * uncertainty_weights.mean()
        elif modality_present[0]:
            weighted_fused = fused * uncertainty_weights[0]
        else:
            weighted_fused = fused * uncertainty_weights[1]
        
        uncertainty = torch.ones(B, S, device=fused.device) * self.log_uncertainty.exp().mean()
        
        output = self.output_proj(weighted_fused)
        return output, uncertainty