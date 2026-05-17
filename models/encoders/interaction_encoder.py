"""Interaction encoder for student-question-concept-time features."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEncoder(nn.Module):
    """Encode timestamps using sinusoidal encoding."""
    
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        
    def forward(self, timestamps):
        """
        Args:
            timestamps: (batch_size, seq_len) or (batch_size, seq_len, 1)
        Returns:
            time_embeddings: (batch_size, seq_len, embed_dim)
        """
        if timestamps.dim() == 2:
            timestamps = timestamps.unsqueeze(-1)
        
        # Sinusoidal encoding
        device = timestamps.device
        batch_size, seq_len, _ = timestamps.shape
        
        # Normalize timestamps - handle potential large values
        timestamps = timestamps.float() / 3600.0  # Convert to hours, (B, S, 1)
        
        # Create position indices (B, S, 1)
        positions = torch.arange(seq_len, device=device).float().unsqueeze(0).unsqueeze(-1)
        positions = positions.expand(batch_size, -1, -1)
        
        # Encode timestamps and positions separately, each getting half the dims
        half_dim = self.embed_dim // 2
        
        # Frequencies for timestamp encoding (half_dim // 2 freqs)
        ts_freqs = torch.exp(torch.arange(0, half_dim, 2, device=device).float() *
                            -(torch.log(torch.tensor(10000.0)) / half_dim))  # (half_dim//2,)
        
        # Frequencies for position encoding (half_dim // 2 freqs)
        pos_freqs = torch.exp(torch.arange(0, half_dim, 2, device=device).float() *
                             -(torch.log(torch.tensor(10000.0)) / half_dim))  # (half_dim//2,)
        
        # Timestamp sinusoidal encoding: (B, S, 1) * (half_dim//2,) -> (B, S, half_dim//2)
        ts_sin = torch.sin(timestamps * ts_freqs)
        ts_cos = torch.cos(timestamps * ts_freqs)
        
        # Position sinusoidal encoding: (B, S, 1) * (half_dim//2,) -> (B, S, half_dim//2)
        pos_sin = torch.sin(positions * pos_freqs)
        pos_cos = torch.cos(positions * pos_freqs)
        
        # Interleave sin/cos for each, then concatenate
        ts_emb = torch.zeros(batch_size, seq_len, half_dim, device=device)
        ts_emb[..., 0::2] = ts_sin
        ts_emb[..., 1::2] = ts_cos
        
        pos_emb = torch.zeros(batch_size, seq_len, half_dim, device=device)
        pos_emb[..., 0::2] = pos_sin
        pos_emb[..., 1::2] = pos_cos
        
        # Concatenate timestamp and position embeddings -> (B, S, embed_dim)
        time_emb = torch.cat([ts_emb, pos_emb], dim=-1)
        
        return time_emb


class InteractionEncoder(nn.Module):
    """Encode interaction features (student, question, concept, time)."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # FIXED: Access nested config correctly
        model_config = config['model']
        interaction_config = model_config['interaction']
        
        # Embeddings - use model_config for dimensions
        self.student_embed = nn.Embedding(
            model_config['num_students'],
            interaction_config['student_embed_dim']
        )
        
        self.question_embed = nn.Embedding(
            model_config['num_questions'],
            interaction_config['question_embed_dim']
        )
        
        self.concept_embed = nn.Embedding(
            model_config['num_concepts'],
            interaction_config['concept_embed_dim']
        )
        
        # Time encoder
        self.time_encoder = TimeEncoder(interaction_config['time_embed_dim'])
        
        # Fusion layer
        total_dim = (interaction_config['student_embed_dim'] + 
                    interaction_config['question_embed_dim'] + 
                    interaction_config['concept_embed_dim'] + 
                    interaction_config['time_embed_dim'])
        
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, model_config['embed_dim']),
            nn.LayerNorm(model_config['embed_dim']),
            nn.ReLU(),
            nn.Dropout(model_config['dropout'])
        )
        
    def forward(self, student_ids, question_ids, concept_ids, timestamps):
        """
        Args:
            student_ids: (batch_size, seq_len)
            question_ids: (batch_size, seq_len)
            concept_ids: (batch_size, seq_len)
            timestamps: (batch_size, seq_len)
        Returns:
            interaction_emb: (batch_size, seq_len, embed_dim)
        """
        # Get embeddings
        student_emb = self.student_embed(student_ids)  # (B, D_s) if scalar IDs, or (B, S, D_s)
        question_emb = self.question_embed(question_ids)  # (B, S, D_q)
        concept_emb = self.concept_embed(concept_ids)  # (B, S, D_c)
        time_emb = self.time_encoder(timestamps)  # (B, S, D_t)
        
        # Handle case where student_ids is (B,) — expand to match sequence length
        if student_emb.dim() == 2:
            seq_len = question_ids.shape[1]
            student_emb = student_emb.unsqueeze(1).expand(-1, seq_len, -1)  # (B, S, D_s)
        
        # Concatenate
        combined = torch.cat([
            student_emb, question_emb, concept_emb, time_emb
        ], dim=-1)
        
        # Fuse
        interaction_emb = self.fusion(combined)
        
        return interaction_emb