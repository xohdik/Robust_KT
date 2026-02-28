"""Noise robustness testing."""

import torch
import numpy as np
from tqdm import tqdm
import logging

from training.metrics import compute_metrics

logger = logging.getLogger(__name__)


def add_gaussian_noise(tensor, noise_level):
    """Add Gaussian noise to tensor."""
    noise = torch.randn_like(tensor) * noise_level
    return tensor + noise


def add_uniform_noise(tensor, noise_level):
    """Add uniform noise to tensor."""
    noise = (torch.rand_like(tensor) * 2 - 1) * noise_level
    return tensor + noise


def add_adversarial_noise(model, batch, noise_level, device):
    """Add adversarial noise using FGSM."""
    batch = {k: v.clone() if isinstance(v, torch.Tensor) else v 
             for k, v in batch.items()}
    
    # Enable gradient for behavior features
    batch['behavior'].requires_grad = True
    
    # Forward pass
    outputs = model(batch)
    
    # Compute loss
    loss_fn = torch.nn.BCEWithLogitsLoss()
    pred = outputs['predictions']
    target = batch['correct']
    mask = batch['mask']
    
    loss = loss_fn(pred[mask], target[mask])
    
    # Backward pass to get gradients
    model.zero_grad()
    loss.backward()
    
    # Get gradient of behavior features
    grad = batch['behavior'].grad
    
    # Add adversarial noise (FGSM)
    if grad is not None:
        noise = noise_level * torch.sign(grad)
        batch['behavior'] = batch['behavior'].detach() + noise
    
    return batch


def test_noise_robustness(model, test_loader, config, device):
    """
    Test model robustness to different types of noise.
    """
    model.eval()
    
    noise_rates = config['robustness']['noise']['test_noise_rates']
    noise_types = config['robustness']['noise']['noise_types']
    
    results = {}
    
    for noise_type in noise_types:
        logger.info(f"Testing noise type: {noise_type}")
        type_results = {}
        
        for rate in noise_rates:
            logger.info(f"  Noise rate: {rate}")
            
            all_preds = []
            all_labels = []
            
            with torch.no_grad():
                for batch in tqdm(test_loader, desc=f"{noise_type} {rate}"):
                    # Move to device
                    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                            for k, v in batch.items()}
                    
                    # Add noise
                    if rate > 0:
                        if noise_type == 'gaussian':
                            batch['behavior'] = add_gaussian_noise(
                                batch['behavior'], rate
                            )
                        elif noise_type == 'uniform':
                            batch['behavior'] = add_uniform_noise(
                                batch['behavior'], rate
                            )
                        elif noise_type == 'adversarial' and config['robustness']['adversarial']['enabled']:
                            # Adversarial noise needs gradient, handled separately
                            pass
                    
                    # Forward pass
                    outputs = model(batch)
                    
                    preds = torch.sigmoid(outputs['predictions'])
                    labels = batch['correct']
                    mask = batch['mask']
                    mask[:, 0] = 0
                    
                    valid = mask.bool()
                    all_preds.append(preds[valid].cpu().numpy())
                    all_labels.append(labels[valid].cpu().numpy())
            
            all_preds = np.concatenate(all_preds)
            all_labels = np.concatenate(all_labels)
            
            metrics = compute_metrics(all_labels, all_preds)
            type_results[f'rate_{rate}'] = metrics
            
            logger.info(f"    AUC: {metrics['auc']:.4f}, AP: {metrics['ap']:.4f}")
        
        # Compute robustness score
        base_auc = type_results['rate_0.0']['auc']
        robustness_scores = {}
        
        for rate in noise_rates[1:]:
            drop = base_auc - type_results[f'rate_{rate}']['auc']
            robustness_scores[f'drop_at_{rate}'] = drop
        
        type_results['robustness_scores'] = robustness_scores
        results[noise_type] = type_results
    
    return results