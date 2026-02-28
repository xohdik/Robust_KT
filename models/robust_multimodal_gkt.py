"""Main Robust Multimodal GKT Model."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders.interaction_encoder import InteractionEncoder
from .encoders.behavior_encoder import BehaviorEncoder
from .encoders.missing_modality_handler import MissingModalityHandler
from .fusion.cross_modal_attention import RobustCrossModalFusion
from .gnn.heterogeneous_gat import HeterogeneousGAT
from .predictor.uncertainty_predictor import UncertaintyPredictor


class RobustMultimodalGKT(nn.Module):
    """Robust Multimodal Graph Knowledge Tracing model."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        model_config = config['model']  # Get model config once
        
        # Modality encoders
        self.interaction_encoder = InteractionEncoder(config)
        self.behavior_encoder = BehaviorEncoder(config)
        
        # Missing modality handler
        self.missing_handler = MissingModalityHandler(config)
        
        # Fusion module
        self.fusion = RobustCrossModalFusion(config)
        
        # GNN for question-concept graph
        self.gnn = HeterogeneousGAT(config)
        
        # Uncertainty-aware predictor
        self.predictor = UncertaintyPredictor(config)
        
        # Output projection - FIXED: use model_config
        self.output_proj = nn.Linear(model_config['embed_dim'], 1)
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.1)
    
    def build_gnn_graph(self, questions, concepts):
        """Build question-concept graph for GNN."""
        self.gnn.build_graph(questions, concepts)
    
    def forward(self, batch):
        """
        Forward pass.
        
        Args:
            batch: Dictionary containing:
                - student_id: (B, S)
                - questions: (B, S)
                - concepts: (B, S)
                - timestamps: (B, S)
                - correct: (B, S) (target)
                - behavior: (B, S, 5)
                - behavior_mask: (B, S, 5)
                - mask: (B, S)
        Returns:
            Dictionary with predictions and auxiliary outputs
        """
        # Get masks
        mask = batch['mask']  # (B, S)
        
        # Encode interaction modality
        interaction_emb = self.interaction_encoder(
            batch['student_id'],
            batch['questions'],
            batch['concepts'],
            batch['timestamps']
        )  # (B, S, D)
        
        # Encode behavior modality (with missing handling)
        behavior_emb = self.behavior_encoder(
            batch['behavior'],
            mask,
            batch.get('behavior_mask')
        )  # (B, S, D)
        
        # Handle missing modalities
        modality_embs = {
            'interaction': interaction_emb,
            'behavior': behavior_emb
        }
        
        modality_present = {
            'interaction': torch.ones_like(mask, dtype=torch.bool),
            'behavior': mask  # Behavior may be missing
        }
        
        processed_embs, imputation_loss = self.missing_handler(
            modality_embs,
            modality_present
        )
        
        # Cross-modal fusion
        fused, uncertainty = self.fusion(
            [processed_embs['interaction'], processed_embs['behavior']],
            [True, True]  # Both available after handling
        )
        
        # Apply GNN to get enhanced question embeddings
        question_emb = self.gnn.get_question_embeddings(
            batch['questions'],
            batch['concepts']
        )
        
        # Combine fused representation with GNN-enhanced question embeddings
        combined = fused + question_emb
        
        # Predict with uncertainty
        pred, pred_uncertainty = self.predictor(combined)
        
        # Apply output projection - FIXED: use the output_proj layer
        pred = self.output_proj(pred)
        
        # Apply mask
        pred = pred.squeeze(-1) * mask.float()
        
        # Overall uncertainty (combine fusion and prediction uncertainty)
        total_uncertainty = uncertainty + pred_uncertainty.squeeze(-1)
        
        return {
            'predictions': pred,
            'uncertainty': total_uncertainty,
            'imputation_loss': imputation_loss,
            'interaction_emb': interaction_emb,
            'behavior_emb': behavior_emb,
            'fused_emb': fused
        }
    
    def compute_loss(self, batch, outputs, epoch=None, max_epochs=None):
        """Compute training loss."""
        targets = batch['correct'] * batch['mask'].float()
        predictions = outputs['predictions']
        mask = batch['mask']
        
        # Binary cross-entropy loss
        bce_loss = F.binary_cross_entropy_with_logits(
            predictions[mask],
            targets[mask],
            reduction='mean'
        )
        
        # Uncertainty-weighted loss (if using uncertainty)
        if self.config['model']['uncertainty']['enabled']:
            uncertainty = outputs['uncertainty'][mask]
            # Lower weight for high uncertainty samples
            weights = 1.0 / (uncertainty + 1.0)
            weights = weights / weights.mean()
            
            weighted_bce = F.binary_cross_entropy_with_logits(
                predictions[mask],
                targets[mask],
                weight=weights,
                reduction='mean'
            )
            
            # Consistency loss (predictions should be consistent with uncertainty)
            consistency_loss = (uncertainty * torch.abs(
                torch.sigmoid(predictions[mask]) - targets[mask]
            )).mean()
            
            loss = (
                weighted_bce + 
                self.config['training']['loss']['uncertainty_weight'] * consistency_loss
            )
        else:
            loss = bce_loss
        
        # Add imputation loss if using variational imputation
        if 'imputation_loss' in outputs and outputs['imputation_loss'] != 0:
            loss = loss + outputs['imputation_loss'] * 0.01
        
        return {
            'loss': loss,
            'bce_loss': bce_loss.item(),
            'uncertainty': outputs['uncertainty'].mean().item() if 'uncertainty' in outputs else 0
        }