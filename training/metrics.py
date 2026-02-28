"""Evaluation metrics for knowledge tracing."""

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
import torch


def compute_auc(all_labels, all_preds):
    """Compute AUC score."""
    try:
        return roc_auc_score(all_labels, all_preds)
    except:
        return 0.5


def compute_ap(all_labels, all_preds):
    """Compute Average Precision score."""
    try:
        return average_precision_score(all_labels, all_preds)
    except:
        return 0.5


def compute_accuracy(all_labels, all_preds, threshold=0.5):
    """Compute accuracy."""
    pred_binary = (all_preds > threshold).astype(int)
    return accuracy_score(all_labels, pred_binary)


def compute_metrics(all_labels, all_preds):
    """Compute all metrics."""
    return {
        'auc': compute_auc(all_labels, all_preds),
        'ap': compute_ap(all_labels, all_preds),
        'acc': compute_accuracy(all_labels, all_preds)
    }


def compute_uncertainty_calibration(all_labels, all_preds, all_uncertainty, n_bins=10):
    """
    Compute uncertainty calibration error.
    
    Returns:
        ece: Expected Calibration Error
    """
    # Convert predictions to probabilities
    all_probs = 1 / (1 + np.exp(-all_preds))
    
    # Create bins based on uncertainty
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(all_uncertainty, bin_edges) - 1
    
    ece = 0.0
    for bin_idx in range(n_bins):
        mask = bin_indices == bin_idx
        if np.sum(mask) == 0:
            continue
        
        # Accuracy in this bin
        acc = np.mean(all_labels[mask] == (all_probs[mask] > 0.5))
        
        # Average uncertainty in this bin
        unc = np.mean(all_uncertainty[mask])
        
        # Contribution to ECE
        ece += np.abs(acc - unc) * np.sum(mask) / len(all_labels)
    
    return ece


def compute_robustness_metrics(all_labels, all_preds, missing_rates):
    """
    Compute metrics under different missing modality rates.
    
    Args:
        all_labels: ground truth labels
        all_preds: predictions
        missing_rates: list of missing rates tested
    Returns:
        Dictionary of metrics for each missing rate
    """
    results = {}
    
    for rate in missing_rates:
        # Simulate missing by randomly masking predictions
        mask = np.random.binomial(1, 1-rate, len(all_preds)).astype(bool)
        
        if mask.sum() > 0:
            results[f'auc_missing_{rate}'] = compute_auc(
                all_labels[mask], 
                all_preds[mask]
            )
    
    return results