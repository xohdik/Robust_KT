"""Missing modality handler for robust multimodal learning."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VariationalImputation(nn.Module):
    """Variational imputation for missing modalities."""
    
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim * 2)  # mu + log_var
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        
    def forward(self, x, mask):
        """
        Args:
            x: (batch_size * seq_len, input_dim) - with zeros for missing
            mask: (batch_size * seq_len, input_dim) - 1 for available, 0 for missing
        Returns:
            imputed: (batch_size * seq_len, input_dim)
            kl_loss: scalar
        """
        # Encode available features
        encoded = self.encoder(x)
        mu, log_var = encoded.chunk(2, dim=-1)
        
        # Reparameterization trick
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        z = mu + eps * std
        
        # Decode
        reconstructed = self.decoder(z)
        
        # Compute KL divergence loss
        kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
        kl_loss = kl_loss / x.shape[0]
        
        # Combine original (where available) with reconstructed (where missing)
        imputed = x * mask + reconstructed * (1 - mask)
        
        return imputed, kl_loss


class MissingModalityHandler(nn.Module):
    """Handle missing modalities through masking, imputation, or learning."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Access nested config correctly
        model_config = config['model']
        missing_config = model_config['missing_modality']
        
        self.mode = missing_config['mask_token']
        self.imputation_type = missing_config['imputation']
        
        # Learnable mask tokens per modality
        if self.mode == 'learnable':
            self.mask_token = nn.Parameter(
                torch.randn(1, 1, model_config['embed_dim']) * 0.1
            )
        
        # Imputation network
        if self.imputation_type == 'variational':
            self.imputation = VariationalImputation(
                model_config['embed_dim'],  # input_dim = embed_dim
                model_config['hidden_dim']   # hidden_dim for encoder
            )
        
    def forward(self, modality_embeddings, modality_masks):
        """
        Args:
            modality_embeddings: Dict of {modality_name: tensor (B, S, D)}
            modality_masks: Dict of {modality_name: tensor (B, S)} - 1 if modality exists
        Returns:
            processed_embeddings: Dict with missing modalities handled
            imputation_loss: scalar (if variational imputation used)
        """
        processed = {}
        imputation_loss = 0.0
        
        for name, emb in modality_embeddings.items():
            if name not in modality_masks:
                # Modality completely missing
                if self.mode == 'zero':
                    processed[name] = torch.zeros_like(emb)
                elif self.mode == 'learnable':
                    mask_token = self.mask_token.expand_as(emb)
                    processed[name] = mask_token
                else:  # mean
                    processed[name] = emb.mean(dim=1, keepdim=True).expand_as(emb)
            else:
                mask = modality_masks[name].unsqueeze(-1).float()  # (B, S, 1)
                
                if self.imputation_type == 'simple':
                    # Simple masking (zero out missing)
                    processed[name] = emb * mask
                    
                elif self.imputation_type == 'variational':
                    # Reshape for imputation network
                    batch_size, seq_len, embed_dim = emb.shape
                    
                    # Flatten for processing
                    emb_flat = emb.reshape(-1, embed_dim)  # (B*S, D)
                    mask_flat = mask.expand_as(emb).reshape(-1, embed_dim)  # (B*S, D)
                    
                    # Apply variational imputation
                    imputed_flat, kl = self.imputation(emb_flat, mask_flat)
                    
                    # Reshape back
                    imputed = imputed_flat.reshape(batch_size, seq_len, embed_dim)
                    processed[name] = imputed
                    imputation_loss += kl
                    
                else:  # 'transformer' - handled by behavior encoder
                    processed[name] = emb
        
        return processed, imputation_loss