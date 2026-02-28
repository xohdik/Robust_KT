"""Trainer for Robust Multimodal GKT."""

import os
import time
import json
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import logging

from .metrics import compute_metrics, compute_uncertainty_calibration
from robustness.missing_modality import test_missing_modality
from robustness.noise_injection import test_noise_robustness

logger = logging.getLogger('robust_gkt')


class RobustTrainer:
    """Trainer with robustness testing capabilities."""
    
    def __init__(self, model, train_loader, val_loader, test_loader, config, device):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.device = device
        
        # Build GNN graph from training data
        self._build_gnn_graph()
        
        # Optimizer
        tcfg = config['training']
        if tcfg['optimizer'] == 'adam':
            self.optimizer = torch.optim.Adam(
                model.parameters(),
                lr=tcfg['learning_rate'],
                weight_decay=tcfg['weight_decay']
            )
        elif tcfg['optimizer'] == 'adamw':
            self.optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=tcfg['learning_rate'],
                weight_decay=tcfg['weight_decay']
            )
        
        # Scheduler
        if tcfg['scheduler'] == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=tcfg['scheduler_params']['T_max'],
                eta_min=tcfg['scheduler_params']['eta_min']
            )
        else:
            self.scheduler = None
        
        # Gradient clipping
        self.grad_clip = tcfg['grad_clip']
        
        # Early stopping
        es_cfg = tcfg['early_stopping']
        self.best_metric = -float('inf') if es_cfg['mode'] == 'max' else float('inf')
        self.patience_counter = 0
        self.best_epoch = 0
        
        # History
        self.history = {
            'train_loss': [],
            'val_auc': [],
            'val_ap': [],
            'val_acc': [],
            'val_uncertainty': [],
            'learning_rates': []
        }
    
    def _build_gnn_graph(self):
        """Build question-concept graph from training data."""
        if not self.config['model']['gnn']['enabled']:
            return
        
        logger.info("Building question-concept graph...")
        all_q, all_c = [], []
        
        for batch in self.train_loader:
            q = batch['questions'].numpy().flatten()
            c = batch['concepts'].numpy().flatten()
            mask = batch['mask'].numpy().flatten()
            
            all_q.extend(q[mask])
            all_c.extend(c[mask])
        
        all_q = np.array(all_q)
        all_c = np.array(all_c)
        
        self.model.build_gnn_graph(all_q, all_c)
        logger.info(f"Graph built with {len(np.unique(all_q))} questions, "
                   f"{len(np.unique(all_c))} concepts")
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        n_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch)
            loss_dict = self.model.compute_loss(batch, outputs, epoch)
            loss = loss_dict['loss']
            
            # Backward pass
            loss.backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            n_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'avg_loss': f"{total_loss/n_batches:.4f}"
            })
        
        return total_loss / n_batches
    
    @torch.no_grad()
    def evaluate(self, loader, prefix='val'):
        """Evaluate on a dataset."""
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_uncertainty = []
        
        for batch in loader:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}
            
            outputs = self.model(batch)
            
            preds = torch.sigmoid(outputs['predictions'])
            labels = batch['correct']
            mask = batch['mask']
            
            # Skip first prediction
            mask[:, 0] = 0
            
            valid = mask.bool()
            all_preds.append(preds[valid].cpu().numpy())
            all_labels.append(labels[valid].cpu().numpy())
            
            if 'uncertainty' in outputs:
                all_uncertainty.append(outputs['uncertainty'][valid].cpu().numpy())
        
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        
        # Compute metrics
        metrics = compute_metrics(all_labels, all_preds)
        
        # Compute uncertainty calibration if available
        if all_uncertainty:
            all_uncertainty = np.concatenate(all_uncertainty)
            metrics['ece'] = compute_uncertainty_calibration(
                all_labels, all_preds, all_uncertainty
            )
        
        return metrics
    
    def test_robustness(self):
        """Run robustness tests."""
        logger.info("\n" + "="*60)
        logger.info("RUNNING ROBUSTNESS TESTS")
        logger.info("="*60)
        
        results = {}
        
        # Test missing modality robustness
        if self.config['robustness']['missing_modality']['test_rates']:
            logger.info("\n--- Missing Modality Tests ---")
            missing_results = test_missing_modality(
                self.model, self.test_loader, self.config, self.device
            )
            results['missing_modality'] = missing_results
        
        # Test noise robustness
        if self.config['robustness']['noise']['enabled']:
            logger.info("\n--- Noise Robustness Tests ---")
            noise_results = test_noise_robustness(
                self.model, self.test_loader, self.config, self.device
            )
            results['noise'] = noise_results
        
        return results
    
    def train(self):
        """Main training loop."""
        tcfg = self.config['training']
        es_cfg = tcfg['early_stopping']
        
        logger.info("Starting training...")
        
        for epoch in range(1, tcfg['epochs'] + 1):
            t0 = time.time()
            
            # Train
            train_loss = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.evaluate(self.val_loader, 'val')
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_auc'].append(val_metrics['auc'])
            self.history['val_ap'].append(val_metrics['ap'])
            self.history['val_acc'].append(val_metrics['acc'])
            if 'ece' in val_metrics:
                self.history['val_uncertainty'].append(val_metrics['ece'])
            
            # Update learning rate
            if self.scheduler:
                self.scheduler.step()
                current_lr = self.scheduler.get_last_lr()[0]
            else:
                current_lr = self.optimizer.param_groups[0]['lr']
            self.history['learning_rates'].append(current_lr)
            
            # Logging
            dt = time.time() - t0
            logger.info(
                f"Epoch {epoch}/{tcfg['epochs']} | "
                f"Loss: {train_loss:.4f} | "
                f"Val AUC: {val_metrics['auc']:.4f} | "
                f"Val AP: {val_metrics['ap']:.4f} | "
                f"Val Acc: {val_metrics['acc']:.4f} | "
                f"LR: {current_lr:.6f} | Time: {dt:.1f}s"
            )
            
            # Early stopping
            current = val_metrics[es_cfg['metric']]
            improved = (current > self.best_metric) if es_cfg['mode'] == 'max' else (current < self.best_metric)
            
            if improved:
                self.best_metric = current
                self.patience_counter = 0
                self.best_epoch = epoch
                
                if self.config['logging']['save_best']:
                    self._save_checkpoint(epoch, is_best=True)
                    logger.info(f"New best model! {es_cfg['metric']}: {current:.4f}")
            else:
                self.patience_counter += 1
                if self.patience_counter >= es_cfg['patience']:
                    logger.info(f"Early stopping at epoch {epoch}. "
                               f"Best {es_cfg['metric']}: {self.best_metric:.4f} at epoch {self.best_epoch}")
                    break
            
            # Regular checkpoint
            if epoch % self.config['logging']['save_every'] == 0:
                self._save_checkpoint(epoch)
        
        # Load best model
        self._load_best_checkpoint()
        
        # Final test evaluation
        logger.info("\n" + "="*60)
        logger.info("FINAL TEST EVALUATION")
        logger.info("="*60)
        
        test_metrics = self.evaluate(self.test_loader, 'test')
        logger.info(
            f"Test Results | AUC: {test_metrics['auc']:.4f} | "
            f"AP: {test_metrics['ap']:.4f} | Acc: {test_metrics['acc']:.4f}"
        )
        
        # Run robustness tests
        robustness_results = self.test_robustness()
        
        # Save all results
        self._save_results(test_metrics, robustness_results)
        
        return {
            'test_metrics': test_metrics,
            'robustness': robustness_results,
            'best_epoch': self.best_epoch,
            'best_val_metric': self.best_metric,
            'history': self.history
        }
    
    def _save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint."""
        save_dir = self.config['logging']['save_dir']
        os.makedirs(save_dir, exist_ok=True)
        
        filename = 'best_model.pt' if is_best else f'epoch_{epoch}.pt'
        path = os.path.join(save_dir, filename)
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_metric': self.best_metric,
            'history': self.history,
            'config': self.config
        }, path)
        
        logger.info(f"Saved checkpoint to {path}")
    
    def _load_best_checkpoint(self):
        """Load the best model checkpoint."""
        path = os.path.join(self.config['logging']['save_dir'], 'best_model.pt')
        
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Loaded best model from epoch {checkpoint['epoch']}")
    
    def _save_results(self, test_metrics, robustness_results):
        """Save all results to JSON."""
        results_dir = self.config['logging']['results_dir']
        os.makedirs(results_dir, exist_ok=True)
        
        results = {
            'test_metrics': test_metrics,
            'robustness': robustness_results,
            'best_epoch': self.best_epoch,
            'best_val_metric': self.best_metric,
            'history': self.history,
            'config': self.config
        }
        
        path = os.path.join(results_dir, 'results.json')
        with open(path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Results saved to {path}")