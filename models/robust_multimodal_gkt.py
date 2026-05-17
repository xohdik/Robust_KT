"""Robust Multimodal GKT — v3 with question-response joint embedding.

Key change: Instead of separate response_embed(0/1), uses joint
qr_embed(question_id * 2 + correct). This is the DKT core insight —
the model learns different knowledge updates for "got Q5 right" vs
"got Q10 right" vs "got Q5 wrong".
"""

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
    """Robust Multimodal GKT with question-response joint embedding."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        model_config = config['model']
        embed_dim = model_config['embed_dim']
        num_questions = model_config['num_questions']
        
        # === Encoders ===
        self.interaction_encoder = InteractionEncoder(config)
        self.behavior_encoder = BehaviorEncoder(config)
        
        # === Question-Response JOINT embedding (the DKT trick) ===
        # Index = question_id * 2 + correct (0 or 1)
        # So question 5 correct → index 11, question 5 incorrect → index 10
        # This learns DIFFERENT representations for each (question, outcome) pair
        self.qr_embed = nn.Embedding(num_questions * 2, embed_dim)
        
        # Simple response embed as fallback/complement
        self.response_embed = nn.Embedding(3, embed_dim, padding_idx=2)
        
        # === Missing modality handler ===
        self.missing_handler = MissingModalityHandler(config)
        
        # === Per-position fusion ===
        self.fusion = RobustCrossModalFusion(config)
        
        # === GNN ===
        self.gnn = HeterogeneousGAT(config)
        
        # === Causal Transformer ===
        ct_config = model_config.get('causal_transformer', {})
        ct_layers = ct_config.get('num_layers', 2)
        ct_heads = ct_config.get('num_heads', model_config['fusion']['num_heads'])
        ct_ff = ct_config.get('dim_feedforward', model_config['hidden_dim'])
        ct_dropout = ct_config.get('dropout', model_config['dropout'])
        
        causal_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=ct_heads,
            dim_feedforward=ct_ff,
            dropout=ct_dropout,
            batch_first=True,
            norm_first=True
        )
        self.causal_transformer = nn.TransformerEncoder(
            causal_layer,
            num_layers=ct_layers,
            norm=nn.LayerNorm(embed_dim)
        )
        
        # === Start token ===
        self.start_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.1)
        
        # === Predictor ===
        self.uncertainty_enabled = model_config['uncertainty']['enabled']
        if self.uncertainty_enabled:
            self.predictor = UncertaintyPredictor(config)
        else:
            pred_config = model_config['predictor']
            layers = []
            in_dim = embed_dim
            for _ in range(pred_config['num_layers'] - 1):
                layers.extend([
                    nn.Linear(in_dim, pred_config['hidden_dim']),
                    nn.GELU(),
                    nn.Dropout(model_config['dropout'])
                ])
                in_dim = pred_config['hidden_dim']
            layers.append(nn.Linear(in_dim, 1))
            self.simple_predictor = nn.Sequential(*layers)
        
        # === History projection ===
        # Now combines: qr_embed + interaction_emb + fused_behavior
        self.history_proj = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(model_config['dropout'])
        )
        
        # === Prediction combination ===
        self.pred_combine = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(model_config['dropout'])
        )
        
        self.label_smoothing = config['training'].get('label_smoothing', 0.0)
        
        self._init_weights()
        
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
    
    def build_gnn_graph(self, questions, concepts):
        self.gnn.build_graph(questions, concepts)
    
    def forward(self, batch):
        mask = batch['mask']
        B, S = mask.shape
        device = mask.device
        
        # ============================================================
        # STEP 1: Question features (no answer info — for current prediction)
        # ============================================================
        interaction_emb = self.interaction_encoder(
            batch['student_id'],
            batch['questions'],
            batch['concepts'],
            batch['timestamps']
        )
        
        gnn_emb = self.gnn.get_question_embeddings(
            batch['questions'],
            batch['concepts']
        )
        
        question_features = interaction_emb + gnn_emb
        
        # ============================================================
        # STEP 2: Question-Response joint embedding (for history)
        # This is the KEY signal: "what question did they see AND did they get it right"
        # ============================================================
        questions = batch['questions']  # (B, S)
        correct = batch['correct'].long()  # (B, S)
        
        # Joint index: question_id * 2 + correct
        # Clamp correct to [0, 1] for safety
        correct_clamped = correct.clamp(0, 1)
        qr_ids = questions * 2 + correct_clamped  # (B, S)
        
        # Handle padding
        qr_ids = qr_ids * mask.long()  # zero out padded positions
        qr_emb = self.qr_embed(qr_ids)  # (B, S, D)
        
        # Also get simple response embedding
        response_ids = correct.clone()
        response_ids[~mask] = 2
        response_emb = self.response_embed(response_ids)  # (B, S, D)
        
        # ============================================================
        # STEP 3: Behavior encoding
        # ============================================================
        behavior_emb = self.behavior_encoder(
            batch['behavior'],
            mask,
            batch.get('behavior_mask')
        )
        
        # Missing modality handling
        modality_embs = {
            'interaction': interaction_emb,
            'behavior': behavior_emb
        }
        modality_present = {
            'interaction': torch.ones_like(mask, dtype=torch.bool),
            'behavior': mask
        }
        processed_embs, imputation_loss = self.missing_handler(
            modality_embs, modality_present
        )
        
        fused_behavior, uncertainty = self.fusion(
            [processed_embs['interaction'], processed_embs['behavior']],
            [True, True]
        )
        
        # ============================================================
        # STEP 4: History = QR joint embed + interaction + fused behavior
        # ============================================================
        history = self.history_proj(
            torch.cat([qr_emb, interaction_emb, fused_behavior], dim=-1)
        )
        
        # ============================================================
        # STEP 5: Causal transformer
        # ============================================================
        causal_mask = torch.triu(
            torch.ones(S, S, device=device), diagonal=1
        ).bool()
        
        padding_mask = ~mask
        
        knowledge_state = self.causal_transformer(
            history,
            mask=causal_mask,
            src_key_padding_mask=padding_mask
        )
        
        # ============================================================
        # STEP 6: Temporal shift + prediction
        # pred[t] uses knowledge_state[t-1] (history 0..t-1)
        # combined with question_features[t] (what's being asked now)
        # ============================================================
        shifted_state = torch.zeros_like(knowledge_state)
        shifted_state[:, 1:] = knowledge_state[:, :-1]
        shifted_state[:, 0] = self.start_token.squeeze(1)
        
        combined = self.pred_combine(
            torch.cat([shifted_state, question_features], dim=-1)
        )
        
        # Predict
        if self.uncertainty_enabled:
            pred, pred_uncertainty = self.predictor(combined)
            pred = pred.squeeze(-1)
            pred_uncertainty = pred_uncertainty.squeeze(-1)
            total_uncertainty = uncertainty + pred_uncertainty
        else:
            pred = self.simple_predictor(combined).squeeze(-1)
            total_uncertainty = uncertainty
        
        pred = pred * mask.float()
        
        return {
            'predictions': pred,
            'uncertainty': total_uncertainty,
            'imputation_loss': imputation_loss,
            'interaction_emb': interaction_emb,
            'behavior_emb': behavior_emb,
            'fused_emb': fused_behavior
        }
    
    def compute_loss(self, batch, outputs, epoch=None, max_epochs=None):
        targets = batch['correct'].float()
        predictions = outputs['predictions']
        mask = batch['mask'].clone()
        mask[:, 0] = False
        
        valid_mask = mask.bool()
        
        if not valid_mask.any():
            return {
                'loss': torch.tensor(0.0, device=predictions.device, requires_grad=True),
                'bce_loss': 0.0,
                'uncertainty': 0.0
            }
        
        valid_preds = predictions[valid_mask]
        valid_targets = targets[valid_mask]
        
        if self.label_smoothing > 0:
            valid_targets = valid_targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        bce_loss = F.binary_cross_entropy_with_logits(
            valid_preds, valid_targets, reduction='mean'
        )
        
        loss = bce_loss
        
        if self.uncertainty_enabled and self.config['model']['uncertainty']['enabled']:
            unc = outputs['uncertainty'][valid_mask]
            with torch.no_grad():
                weights = 1.0 / (unc.detach() + 1.0)
                weights = weights / weights.mean()
            weighted_bce = F.binary_cross_entropy_with_logits(
                valid_preds, valid_targets, weight=weights, reduction='mean'
            )
            uw = self.config['training']['loss']['uncertainty_weight']
            if uw > 0:
                consistency = (unc * torch.abs(
                    torch.sigmoid(valid_preds) - valid_targets
                )).mean()
                loss = weighted_bce + uw * consistency
        
        if 'imputation_loss' in outputs and outputs['imputation_loss'] != 0:
            loss = loss + outputs['imputation_loss'] * 0.01
        
        return {
            'loss': loss,
            'bce_loss': bce_loss.item(),
            'uncertainty': outputs['uncertainty'].mean().item()
        }