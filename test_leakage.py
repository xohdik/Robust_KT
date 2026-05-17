"""
Leakage Detection Test for KT Models
======================================
Tests whether the model exploits future information.

If AUC drops significantly with causal constraint → leakage confirmed.
If AUC stays similar → model is legitimately good.

Usage:
    python test_leakage.py --checkpoint ./checkpoints/RobustGKT_assist2012_missing0.0_optimized/best_model.pt --gpu 1
"""

import argparse
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.helpers import load_config, set_seed, get_device
from data.preprocessing import preprocess_dataset
from data.dataloader import build_dataloaders
from models.robust_multimodal_gkt import RobustMultimodalGKT


def evaluate_standard(model, loader, device):
    """Standard evaluation (current — potentially leaky)."""
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Standard eval"):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}
            outputs = model(batch)
            
            preds = torch.sigmoid(outputs['predictions'])
            mask = batch['mask'].clone()
            mask[:, 0] = 0  # Skip first position
            
            valid = mask.bool()
            all_preds.append(preds[valid].cpu().numpy())
            all_labels.append(batch['correct'][valid].cpu().numpy())
    
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    
    return {
        'auc': roc_auc_score(all_labels, all_preds),
        'ap': average_precision_score(all_labels, all_preds),
        'n_samples': len(all_labels)
    }


def evaluate_shifted(model, loader, device):
    """
    Shifted evaluation: predict correct[t] using model output at position t-1.
    
    This simulates causal KT evaluation where prediction for question t 
    is made BEFORE seeing the answer to question t.
    
    If standard eval AUC >> shifted eval AUC → future leakage confirmed.
    """
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Shifted eval"):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}
            outputs = model(batch)
            
            preds = torch.sigmoid(outputs['predictions'])
            mask = batch['mask']
            
            # Shifted: use prediction at position t-1 to predict correct[t]
            # pred[t-1] → correct[t]
            shifted_preds = preds[:, :-1]    # positions 0..S-2
            shifted_labels = batch['correct'][:, 1:]  # positions 1..S-1
            shifted_mask = mask[:, 1:] & mask[:, :-1]  # both positions must be valid
            
            valid = shifted_mask.bool()
            if valid.any():
                all_preds.append(shifted_preds[valid].cpu().numpy())
                all_labels.append(shifted_labels[valid].cpu().numpy())
    
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    
    return {
        'auc': roc_auc_score(all_labels, all_preds),
        'ap': average_precision_score(all_labels, all_preds),
        'n_samples': len(all_labels)
    }


def evaluate_random_baseline(loader, device):
    """Random baseline and majority-class baseline."""
    all_labels = []
    
    for batch in loader:
        mask = batch['mask']
        mask[:, 0] = 0
        valid = mask.bool()
        all_labels.append(batch['correct'][valid].numpy())
    
    all_labels = np.concatenate(all_labels)
    
    # Majority class accuracy
    correct_rate = all_labels.mean()
    majority_acc = max(correct_rate, 1 - correct_rate)
    
    # Random AUC should be ~0.5
    random_preds = np.random.random(len(all_labels))
    random_auc = roc_auc_score(all_labels, random_preds)
    
    return {
        'correct_rate': correct_rate,
        'majority_acc': majority_acc,
        'random_auc': random_auc,
        'n_samples': len(all_labels)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, 
                       default='./checkpoints/RobustGKT_assist2012_missing0.0_optimized/best_model.pt')
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    args = parser.parse_args()
    
    set_seed(42)
    device = get_device(args.gpu)
    
    # Load config and checkpoint
    print("Loading checkpoint...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    cfg = checkpoint.get('config', load_config(args.config))
    
    # Load data
    print("Loading data...")
    
    # Try loading from cache first
    cache_path = './data/cache/assist2012_preprocessed.pkl'
    if os.path.exists(cache_path):
        import pickle
        with open(cache_path, 'rb') as f:
            df_dict = pickle.load(f)
        print("Loaded from cache")
    else:
        df_dict = preprocess_dataset(cfg)
    
    # Update config dimensions
    import pandas as pd
    all_data = pd.concat([df_dict['train'], df_dict['val'], df_dict['test']], ignore_index=True)
    cfg['model']['num_students'] = int(all_data['student_id'].max()) + 1
    cfg['model']['num_questions'] = int(all_data['question_id'].max()) + 1
    cfg['model']['num_concepts'] = int(all_data['concept_id'].max()) + 1
    
    _, val_loader, test_loader = build_dataloaders(df_dict, cfg)
    
    # Load model
    print("Loading model...")
    model = RobustMultimodalGKT(cfg)
    state_dict = checkpoint['model_state_dict']
    state_dict.pop('gnn.edge_index', None)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    
    # Build GNN graph
    if cfg['model']['gnn']['enabled']:
        all_q = all_data['question_id'].values
        all_c = all_data['concept_id'].values
        model.build_gnn_graph(all_q, all_c)
    
    # ================================================================
    # RUN TESTS
    # ================================================================
    print("\n" + "="*60)
    print("  LEAKAGE DETECTION TEST")
    print("="*60)
    
    # 1. Baseline
    print("\n[1/3] Computing baselines...")
    baseline = evaluate_random_baseline(test_loader, device)
    print(f"  Correct rate:     {baseline['correct_rate']:.4f}")
    print(f"  Majority-class:   {baseline['majority_acc']:.4f}")
    print(f"  Random AUC:       {baseline['random_auc']:.4f}")
    print(f"  N samples:        {baseline['n_samples']:,}")
    
    # 2. Standard evaluation (current method)
    print("\n[2/3] Standard evaluation (current — full sequence)...")
    standard = evaluate_standard(model, test_loader, device)
    print(f"  AUC:  {standard['auc']:.4f}")
    print(f"  AP:   {standard['ap']:.4f}")
    
    # 3. Shifted evaluation (causal)
    print("\n[3/3] Shifted evaluation (causal — pred[t-1] → correct[t])...")
    shifted = evaluate_shifted(model, test_loader, device)
    print(f"  AUC:  {shifted['auc']:.4f}")
    print(f"  AP:   {shifted['ap']:.4f}")
    
    # ================================================================
    # DIAGNOSIS
    # ================================================================
    auc_drop = standard['auc'] - shifted['auc']
    
    print("\n" + "="*60)
    print("  DIAGNOSIS")
    print("="*60)
    print(f"\n  Standard AUC:  {standard['auc']:.4f}")
    print(f"  Shifted AUC:   {shifted['auc']:.4f}")
    print(f"  AUC drop:      {auc_drop:.4f} ({auc_drop/standard['auc']*100:.1f}%)")
    
    print(f"\n  Published SOTA (DyGKT on ASSIST2012): AUC ~0.7804")
    
    if auc_drop > 0.05:
        print(f"""
  ⚠ LEAKAGE CONFIRMED: AUC drops {auc_drop:.4f} with causal evaluation.
  
  The model exploits future information through:
  1. BehaviorEncoder: non-causal Transformer (sees future behavior)
  2. CrossModalFusion: bidirectional attention (future→past flow)
  
  FIX: Add causal mask to BehaviorEncoder's Transformer:
    causal_mask = torch.triu(torch.ones(S, S), diagonal=1).bool()
    hidden = self.transformer(hidden, mask=causal_mask, 
                              src_key_padding_mask=attention_mask)
  
  The shifted AUC of {shifted['auc']:.4f} is your REAL performance.
  Compare this against published benchmarks.""")
    elif auc_drop > 0.02:
        print(f"""
  ⚠ POSSIBLE LEAKAGE: AUC drops {auc_drop:.4f} with causal evaluation.
  Some future information may be leaking through.
  Consider adding causal masking as a precaution.""")
    else:
        print(f"""
  ✓ NO SIGNIFICANT LEAKAGE: AUC drop is only {auc_drop:.4f}.
  The model appears to be making legitimate predictions.
  Your results are comparable to shifted evaluation.""")
    
    print(f"\n  Your comparable metric for benchmarks: AUC = {shifted['auc']:.4f}")
    print("="*60)


if __name__ == '__main__':
    main()