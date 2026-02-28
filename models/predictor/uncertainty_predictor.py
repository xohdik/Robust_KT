"""Uncertainty-aware predictor for knowledge tracing."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MCDropoutPredictor(nn.Module):
    """Monte Carlo Dropout for uncertainty estimation."""
    
    def __init__(self, input_dim, hidden_dim, num_layers=2, dropout=0.1):
        super().__init__()
        
        layers = []
        in_dim = input_dim
        
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
        
        layers.append(nn.Linear(in_dim, 1))
        
        self.net = nn.Sequential(*layers)
        self.dropout = dropout
        
    def forward(self, x, num_samples=10):
        """
        Returns:
            pred_mean: (B, S, 1)
            pred_std: (B, S, 1)
        """
        # Enable dropout during inference
        self.train()
        
        predictions = []
        for _ in range(num_samples):
            pred = self.net(x)
            predictions.append(pred)
        
        # Switch back to eval mode
        self.eval()
        
        # Stack predictions
        pred_stack = torch.stack(predictions, dim=0)  # (num_samples, B, S, 1)
        
        # Compute mean and std
        pred_mean = pred_stack.mean(dim=0)
        pred_std = pred_stack.std(dim=0)
        
        return pred_mean, pred_std


class EnsemblePredictor(nn.Module):
    """Ensemble of predictors for uncertainty estimation."""
    
    def __init__(self, input_dim, hidden_dim, num_ensembles=5, num_layers=2, dropout=0.1):
        super().__init__()
        
        self.num_ensembles = num_ensembles
        self.ensemble = nn.ModuleList()
        
        for _ in range(num_ensembles):
            layers = []
            in_dim = input_dim
            
            for _ in range(num_layers - 1):
                layers.extend([
                    nn.Linear(in_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                ])
                in_dim = hidden_dim
            
            layers.append(nn.Linear(in_dim, 1))
            
            self.ensemble.append(nn.Sequential(*layers))
    
    def forward(self, x):
        """
        Returns:
            pred_mean: (B, S, 1)
            pred_std: (B, S, 1)
        """
        predictions = []
        for net in self.ensemble:
            pred = net(x)
            predictions.append(pred)
        
        pred_stack = torch.stack(predictions, dim=0)
        pred_mean = pred_stack.mean(dim=0)
        pred_std = pred_stack.std(dim=0)
        
        return pred_mean, pred_std


class UncertaintyPredictor(nn.Module):
    """Uncertainty-aware predictor with multiple uncertainty estimation methods."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # FIXED: Access nested config correctly
        model_config = config['model']
        uncertainty_config = model_config['uncertainty']
        predictor_config = model_config['predictor']
        
        self.method = uncertainty_config['method']
        
        if self.method == 'mc_dropout':
            self.predictor = MCDropoutPredictor(
                input_dim=model_config['embed_dim'],
                hidden_dim=predictor_config['hidden_dim'],
                num_layers=predictor_config['num_layers'],
                dropout=model_config['dropout']
            )
            self.num_samples = uncertainty_config['num_samples']
            
        elif self.method == 'ensemble':
            self.predictor = EnsemblePredictor(
                input_dim=model_config['embed_dim'],
                hidden_dim=predictor_config['hidden_dim'],
                num_ensembles=uncertainty_config['num_ensembles'],
                num_layers=predictor_config['num_layers'],
                dropout=model_config['dropout']
            )
            
        elif self.method == 'bayesian':
            # Bayesian linear layer
            self.weight_mu = nn.Parameter(torch.randn(model_config['embed_dim'], 1) * 0.1)
            self.weight_logvar = nn.Parameter(torch.zeros(model_config['embed_dim'], 1))
            self.bias_mu = nn.Parameter(torch.zeros(1))
            self.bias_logvar = nn.Parameter(torch.zeros(1))
            
        else:
            # Standard deterministic predictor
            layers = []
            in_dim = model_config['embed_dim']
            
            for _ in range(predictor_config['num_layers'] - 1):
                layers.extend([
                    nn.Linear(in_dim, predictor_config['hidden_dim']),
                    nn.ReLU(),
                    nn.Dropout(model_config['dropout'])
                ])
                in_dim = predictor_config['hidden_dim']
            
            layers.append(nn.Linear(in_dim, 1))
            self.predictor = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, embed_dim)
        Returns:
            pred: (batch_size, seq_len, 1)
            uncertainty: (batch_size, seq_len, 1)
        """
        if self.method == 'mc_dropout':
            pred, uncertainty = self.predictor(x, self.num_samples)
            
        elif self.method == 'ensemble':
            pred, uncertainty = self.predictor(x)
            
        elif self.method == 'bayesian':
            # Sample weights
            weight_std = torch.exp(0.5 * self.weight_logvar)
            bias_std = torch.exp(0.5 * self.bias_logvar)
            
            eps_w = torch.randn_like(self.weight_mu)
            eps_b = torch.randn_like(self.bias_mu)
            
            weight = self.weight_mu + eps_w * weight_std
            bias = self.bias_mu + eps_b * bias_std
            
            # Linear prediction
            pred = torch.matmul(x, weight) + bias
            
            # Uncertainty from weight variance
            uncertainty = torch.matmul(x**2, weight_std**2) + bias_std**2
            uncertainty = torch.sqrt(uncertainty + 1e-8)
            
        else:
            # Deterministic
            pred = self.predictor(x)
            uncertainty = torch.zeros_like(pred)
        
        return pred, uncertainty