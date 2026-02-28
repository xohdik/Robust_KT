"""Missing modality robustness testing."""

import torch
import numpy as np
from tqdm import tqdm
import logging

from training.metrics import compute_metrics

logger = logging.getLogger(__name__)


def test_missing_modality(model, test_loader, config, device):
    """
    Test model robustness to missing modalities.
    
    Tests different missing rates and patterns.
    """
    model.eval()
    
    missing_rates = config['robustness']['missing_modality']['test_rates']
    results = {}
    
    for rate in missing_rates:
        logger.info(f"Testing missing rate: {rate}")
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc=f"Missing rate {rate}"):
                # Move to device
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()}
                
                # Simulate missing behavioral modality
                if rate > 0:
                    # Randomly mask behavioral features
                    behavior_mask = torch.rand_like(batch['behavior'].float()) > rate
                    batch['behavior'] = batch['behavior'] * behavior_mask.float()
                    batch['behavior_mask'] = behavior_mask
                
                # Forward pass
                outputs = model(batch)
                
                preds = torch.sigmoid(outputs['predictions'])
                labels = batch['correct']
                mask = batch['mask']
                mask[:, 0] = 0  # Skip first
                
                valid = mask.bool()
                all_preds.append(preds[valid].cpu().numpy())
                all_labels.append(labels[valid].cpu().numpy())
        
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        
        # Compute metrics
        metrics = compute_metrics(all_labels, all_preds)
        results[f'missing_rate_{rate}'] = metrics
        
        logger.info(f"  AUC: {metrics['auc']:.4f}, AP: {metrics['ap']:.4f}")
    
    # Compute robustness score (AUC drop)
    base_auc = results['missing_rate_0.0']['auc']
    robustness_scores = {}
    
    for rate in missing_rates[1:]:  # Skip 0.0
        drop = base_auc - results[f'missing_rate_{rate}']['auc']
        robustness_scores[f'drop_at_{rate}'] = drop
        logger.info(f"  AUC drop at {rate}: {drop:.4f}")
    
    results['robustness_scores'] = robustness_scores
    
    return results