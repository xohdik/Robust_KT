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
        timestamps = timestamps / 3600  # Convert to hours
        
        # Create position indices
        positions = torch.arange(seq_len, device=device).float().unsqueeze(0).unsqueeze(-1)
        positions = positions.expand(batch_size, -1, -1)
        
        # Combine absolute time and relative position
        time_input = torch.cat([timestamps, positions], dim=-1)
        
        # Project to embedding dimension
        freqs = torch.exp(torch.arange(0, self.embed_dim, 2, device=device).float() * 
                         -(torch.log(torch.tensor(10000.0)) / self.embed_dim))
        
        time_emb = torch.zeros(batch_size, seq_len, self.embed_dim, device=device)
        time_emb[..., 0::2] = torch.sin(time_input * freqs)
        time_emb[..., 1::2] = torch.cos(time_input * freqs)
        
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
        student_emb = self.student_embed(student_ids)  # (B, S, D_s)
        question_emb = self.question_embed(question_ids)  # (B, S, D_q)
        concept_emb = self.concept_embed(concept_ids)  # (B, S, D_c)
        time_emb = self.time_encoder(timestamps)  # (B, S, D_t)
        
        # Concatenate
        combined = torch.cat([
            student_emb, question_emb, concept_emb, time_emb
        ], dim=-1)
        
        # Fuse
        interaction_emb = self.fusion(combined)
        
        return interaction_emb