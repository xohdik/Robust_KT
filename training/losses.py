"""Loss functions for robust training."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RobustBCEWithLogitsLoss(nn.Module):
    """Binary cross-entropy loss with robustness options."""
    
    def __init__(self, uncertainty_weighted=True, label_smoothing=0.0):
        super().__init__()
        self.uncertainty_weighted = uncertainty_weighted
        self.label_smoothing = label_smoothing
        
    def forward(self, pred, target, uncertainty=None, mask=None):
        """
        Args:
            pred: (B, S) predictions
            target: (B, S) targets
            uncertainty: (B, S) uncertainty estimates
            mask: (B, S) mask
        """
        if mask is not None:
            pred = pred[mask]
            target = target[mask]
            if uncertainty is not None:
                uncertainty = uncertainty[mask]
        
        # Label smoothing
        if self.label_smoothing > 0:
            target = target * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        # Base loss
        loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        
        # Uncertainty weighting
        if self.uncertainty_weighted and uncertainty is not None:
            # Lower weight for high uncertainty samples
            weights = 1.0 / (uncertainty + 1.0)
            weights = weights / weights.mean()
            loss = loss * weights
        
        return loss.mean()


class UncertaintyAwareLoss(nn.Module):
    """Loss that encourages meaningful uncertainty estimates."""
    
    def __init__(self, alpha=0.1):
        super().__init__()
        self.alpha = alpha
        
    def forward(self, pred, target, uncertainty, mask=None):
        """
        Uncertainty-aware loss: higher penalty when uncertainty is misaligned with error.
        """
        if mask is not None:
            pred = pred[mask]
            target = target[mask]
            uncertainty = uncertainty[mask]
        
        # Prediction error
        error = torch.abs(torch.sigmoid(pred) - target)
        
        # Uncertainty should be high when error is high
        uncertainty_loss = F.mse_loss(uncertainty, error)
        
        # Prediction loss
        pred_loss = F.binary_cross_entropy_with_logits(pred, target)
        
        return pred_loss + self.alpha * uncertainty_loss


class ConsistencyLoss(nn.Module):
    """Consistency loss for multimodal learning."""
    
    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, emb1, emb2, mask=None):
        """
        Encourage consistency between different modality embeddings.
        """
        if mask is not None:
            emb1 = emb1[mask]
            emb2 = emb2[mask]
        
        # Normalize embeddings
        emb1 = F.normalize(emb1, dim=-1)
        emb2 = F.normalize(emb2, dim=-1)
        
        # Cosine similarity
        sim = (emb1 * emb2).sum(dim=-1) / self.temperature
        
        # Contrastive loss
        loss = -torch.log_softmax(sim, dim=-1).mean()
        
        return loss