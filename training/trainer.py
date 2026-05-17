"""Trainer for Robust Multimodal GKT — v2 with warmup + cosine schedule."""

import os
import math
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


class WarmupCosineScheduler:
    """Linear warmup then cosine decay."""
    
    def __init__(self, optimizer, warmup_epochs, total_epochs, eta_min=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.eta_min = eta_min
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.last_epoch = 0
    
    def step(self):
        self.last_epoch += 1
        if self.last_epoch <= self.warmup_epochs:
            # Linear warmup
            factor = self.last_epoch / max(1, self.warmup_epochs)
        else:
            # Cosine decay
            progress = (self.last_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            factor = 0.5 * (1 + math.cos(math.pi * progress))
        
        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            group['lr'] = self.eta_min + (base_lr - self.eta_min) * factor
    
    def get_last_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]


class RobustTrainer:
    """Trainer with warmup, mixed precision, gradient accumulation."""
    
    def __init__(self, model, train_loader, val_loader, test_loader, config, device):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.device = device
        
        # Build GNN graph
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
        
        # Scheduler — warmup + cosine or plain cosine
        warmup_epochs = tcfg.get('warmup_epochs', 0)
        if warmup_epochs > 0:
            self.scheduler = WarmupCosineScheduler(
                self.optimizer,
                warmup_epochs=warmup_epochs,
                total_epochs=tcfg['epochs'],
                eta_min=float(tcfg['scheduler_params']['eta_min'])
            )
            logger.info(f"Using warmup ({warmup_epochs} epochs) + cosine schedule")
        elif tcfg['scheduler'] == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=tcfg['scheduler_params']['T_max'],
                eta_min=float(tcfg['scheduler_params']['eta_min'])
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
        
        # Gradient accumulation (effective batch = batch_size * accum_steps)
        self.accumulation_steps = tcfg.get('accumulation_steps', 1)
        
        # Mixed precision
        self.use_amp = (device.type == 'cuda')
        if self.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()
        
    def _build_gnn_graph(self):
        """Build question-concept graph from training data on GPU."""
        if not self.config['model']['gnn']['enabled']:
            return
        
        logger.info("Building question-concept graph on GPU...")
        all_q, all_c = [], []
        
        for batch in self.train_loader:
            q = batch['questions'].cpu().numpy().flatten()
            c = batch['concepts'].cpu().numpy().flatten()
            mask = batch['mask'].cpu().numpy().flatten()
            
            all_q.extend(q[mask.astype(bool)])
            all_c.extend(c[mask.astype(bool)])
        
        q_tensor = torch.tensor(all_q, device=self.device)
        c_tensor = torch.tensor(all_c, device=self.device)
        
        self.model.build_gnn_graph(q_tensor, c_tensor)
        
        n_edges = self.model.gnn.edge_index.shape[1] if hasattr(self.model, 'gnn') else 0
        logger.info(f"Graph built on {self.device} with {n_edges} edges")
    
    def train_epoch(self, epoch):
        """Train one epoch with gradient accumulation + mixed precision."""
        self.model.train()
        
        # Invalidate GNN cache
        if hasattr(self.model, 'gnn') and hasattr(self.model.gnn, '_cache_valid'):
            self.model.gnn._cache_valid = False
            self.model.gnn._cached_embeddings = None
        
        total_loss = 0
        n_batches = 0
        self.optimizer.zero_grad()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for batch_idx, batch in enumerate(pbar):
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}
            
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(batch)
                    loss_dict = self.model.compute_loss(batch, outputs, epoch)
                    loss = loss_dict['loss'] / self.accumulation_steps
                self.scaler.scale(loss).backward()
            else:
                outputs = self.model(batch)
                loss_dict = self.model.compute_loss(batch, outputs, epoch)
                loss = loss_dict['loss'] / self.accumulation_steps
                loss.backward()
            
            # Gradient accumulation step
            if (batch_idx + 1) % self.accumulation_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                    if self.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    if self.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()
                self.optimizer.zero_grad()
            
            total_loss += loss.item() * self.accumulation_steps
            n_batches += 1
            
            pbar.set_postfix({
                'loss': f"{loss.item() * self.accumulation_steps:.4f}",
                'avg_loss': f"{total_loss/n_batches:.4f}"
            })
            
            if batch_idx % self.config['logging']['log_every'] == 0 and batch_idx > 0:
                logger.info(f"  Batch {batch_idx}/{len(self.train_loader)} | Loss: {loss.item() * self.accumulation_steps:.4f}")
        
        return total_loss / n_batches
    
    @torch.no_grad()
    def evaluate(self, loader, prefix='val'):
        """Evaluate with GNN caching."""
        self.model.eval()
        
        # Enable GNN cache
        if hasattr(self.model, 'gnn') and hasattr(self.model.gnn, '_cache_valid'):
            self.model.gnn._cache_valid = False
        
        all_preds = []
        all_labels = []
        all_uncertainty = []
        
        for batch in tqdm(loader, desc=f"Evaluating {prefix}"):
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}
            
            outputs = self.model(batch)
            
            preds = torch.sigmoid(outputs['predictions'])
            labels = batch['correct']
            mask = batch['mask'].clone()
            mask[:, 0] = 0
            
            valid = mask.bool()
            all_preds.append(preds[valid].cpu().numpy())
            all_labels.append(labels[valid].cpu().numpy())
            
            if 'uncertainty' in outputs and outputs['uncertainty'] is not None:
                all_uncertainty.append(outputs['uncertainty'][valid].cpu().numpy())
        
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        
        metrics = compute_metrics(all_labels, all_preds)
        
        if all_uncertainty:
            all_uncertainty = np.concatenate(all_uncertainty)
            metrics['ece'] = compute_uncertainty_calibration(
                all_labels, all_preds, all_uncertainty
            )
        
        return metrics
    
    def test_robustness(self):
        """Run robustness tests."""
        logger.info("\n" + "=" * 60)
        logger.info("RUNNING ROBUSTNESS TESTS")
        logger.info("=" * 60)
        
        results = {}
        
        if self.config['robustness']['missing_modality']['test_rates']:
            logger.info("\n--- Missing Modality Tests ---")
            missing_results = test_missing_modality(
                self.model, self.test_loader, self.config, self.device
            )
            results['missing_modality'] = missing_results
        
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
        logger.info(f"  Warmup: {tcfg.get('warmup_epochs', 0)} epochs")
        logger.info(f"  Label smoothing: {tcfg.get('label_smoothing', 0.0)}")
        logger.info(f"  Weight decay: {tcfg['weight_decay']}")
        logger.info(f"  Grad clip: {tcfg['grad_clip']}")
        logger.info(f"  Batch size: {tcfg['batch_size']}")
        logger.info(f"  Accumulation steps: {self.accumulation_steps}")
        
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
                f"LR: {current_lr:.6f} | Time: {dt/60:.1f}min"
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
                    logger.info(f"  >>> New best! {es_cfg['metric']}: {current:.4f}")
            else:
                self.patience_counter += 1
                logger.info(f"  No improvement ({self.patience_counter}/{es_cfg['patience']})")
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
        logger.info("\n" + "=" * 60)
        logger.info("FINAL TEST EVALUATION")
        logger.info("=" * 60)
        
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
        path = os.path.join(self.config['logging']['save_dir'], 'best_model.pt')
        
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Loaded best model from epoch {checkpoint['epoch']}")
    
    def _save_results(self, test_metrics, robustness_results):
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