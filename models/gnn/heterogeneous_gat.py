"""Heterogeneous Graph Attention Network for question-concept relationships."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class GraphAttentionLayer(nn.Module):
    """Single graph attention layer."""
    
    def __init__(self, in_dim, out_dim, num_heads, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.head_dim = out_dim // num_heads
        
        self.q_proj = nn.Linear(in_dim, out_dim)
        self.k_proj = nn.Linear(in_dim, out_dim)
        self.v_proj = nn.Linear(in_dim, out_dim)
        self.out_proj = nn.Linear(out_dim, out_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)
        
    def forward(self, x, edge_index, edge_weight=None):
        """
        Args:
            x: (num_nodes, in_dim)
            edge_index: (2, num_edges)
            edge_weight: (num_edges,) optional
        Returns:
            out: (num_nodes, out_dim)
        """
        num_nodes = x.shape[0]
        H = self.num_heads
        D = self.head_dim
        
        # Linear projections
        q = self.q_proj(x).view(num_nodes, H, D)
        k = self.k_proj(x).view(num_nodes, H, D)
        v = self.v_proj(x).view(num_nodes, H, D)
        
        # Prepare for attention
        src, dst = edge_index
        
        # Compute attention scores
        q_src = q[src]  # (E, H, D)
        k_dst = k[dst]  # (E, H, D)
        
        attn_scores = (q_src * k_dst).sum(dim=-1) / math.sqrt(D)  # (E, H)
        
        if edge_weight is not None:
            attn_scores = attn_scores + edge_weight.unsqueeze(-1)
        
        # Softmax per destination node
        attn_scores = self.leaky_relu(attn_scores)
        
        # Normalize attention scores
        attn = torch.zeros_like(attn_scores)
        for node in range(num_nodes):
            mask = dst == node
            if mask.any():
                attn[mask] = F.softmax(attn_scores[mask], dim=0)
        
        attn = self.dropout(attn)
        
        # Apply attention to values
        v_src = v[src]  # (E, H, D)
        out = torch.zeros(num_nodes, H, D, device=x.device)
        
        for node in range(num_nodes):
            mask = dst == node
            if mask.any():
                out[node] = (attn[mask].unsqueeze(-1) * v_src[mask]).sum(dim=0)
        
        # Combine heads
        out = out.view(num_nodes, -1)
        out = self.out_proj(out)
        
        return out


class HeterogeneousGAT(nn.Module):
    """Heterogeneous GAT for question-concept graph."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # FIXED: Access nested config correctly
        model_config = config['model']
        gnn_config = model_config['gnn']
        
        # Node type embeddings
        self.question_embed = nn.Embedding(
            model_config['num_questions'],
            model_config['embed_dim']
        )
        
        self.concept_embed = nn.Embedding(
            model_config['num_concepts'],
            model_config['embed_dim']
        )
        
        # GAT layers
        self.gat_layers = nn.ModuleList()
        in_dim = model_config['embed_dim']
        
        for _ in range(gnn_config['num_layers']):
            self.gat_layers.append(
                GraphAttentionLayer(
                    in_dim,
                    model_config['embed_dim'],
                    gnn_config['num_heads'],
                    gnn_config['edge_dropout']
                )
            )
            in_dim = model_config['embed_dim']
        
        # Edge dropout
        self.edge_dropout = gnn_config['edge_dropout']
        
        # Edge predictor for question-concept relationships
        self.edge_predictor = nn.Sequential(
            nn.Linear(model_config['embed_dim'] * 2, model_config['embed_dim']),
            nn.ReLU(),
            nn.Linear(model_config['embed_dim'], 1)
        )
        
        # Cache for graph structure
        self.edge_index = None
        self.cached_embeddings = None
        
    def build_graph(self, questions, concepts):
        """
        Build heterogeneous graph from question-concept pairs.
        
        Args:
            questions: array of question ids
            concepts: array of concept ids
        """
        # Create unique question-concept pairs
        qc_pairs = set(zip(questions, concepts))
        
        # Create edge index
        num_questions = self.config['model']['num_questions']
        
        edges = []
        for q, c in qc_pairs:
            # Question -> Concept
            edges.append([q, c + num_questions])
            # Concept -> Question
            edges.append([c + num_questions, q])
        
        if edges:
            self.edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        else:
            self.edge_index = torch.zeros(2, 0, dtype=torch.long)
        
    def forward(self, node_features, node_types):
        """
        Args:
            node_features: (num_nodes, embed_dim)
            node_types: (num_nodes,) - 0 for question, 1 for concept
        Returns:
            updated_features: (num_nodes, embed_dim)
        """
        if self.edge_index is None or self.edge_index.shape[1] == 0:
            return node_features
        
        x = node_features
        
        # Apply GAT layers with residual connections
        for i, gat_layer in enumerate(self.gat_layers):
            # Edge dropout during training
            if self.training and self.edge_dropout > 0:
                edge_mask = torch.rand(self.edge_index.shape[1]) > self.edge_dropout
                edge_index = self.edge_index[:, edge_mask]
            else:
                edge_index = self.edge_index
            
            # Apply GAT
            new_x = gat_layer(x, edge_index)
            
            # Residual connection
            if self.config['model']['gnn']['residual']:
                x = x + new_x
            else:
                x = new_x
            
            x = F.relu(x)
            x = F.dropout(x, p=self.config['model']['dropout'], training=self.training)
        
        return x
    
    def get_question_embeddings(self, question_ids, concept_ids=None):
        """
        Get embeddings for specific questions.
        
        Args:
            question_ids: (batch_size, seq_len)
            concept_ids: (batch_size, seq_len) optional
        Returns:
            question_emb: (batch_size, seq_len, embed_dim)
        """
        batch_size, seq_len = question_ids.shape
        device = question_ids.device
        
        # Initialize node features
        num_questions = self.config['model']['num_questions']
        num_concepts = self.config['model']['num_concepts']
        num_nodes = num_questions + num_concepts
        
        # Create node features
        node_features = torch.zeros(num_nodes, self.config['model']['embed_dim'], device=device)
        
        # Set question embeddings
        all_q_ids = torch.arange(num_questions, device=device)
        node_features[:num_questions] = self.question_embed(all_q_ids)
        
        # Set concept embeddings
        all_c_ids = torch.arange(num_concepts, device=device)
        node_features[num_questions:] = self.concept_embed(all_c_ids)
        
        # Node types
        node_types = torch.zeros(num_nodes, device=device)
        node_types[num_questions:] = 1
        
        # Apply GNN
        updated_features = self.forward(node_features, node_types)
        
        # Extract requested question embeddings
        question_emb = updated_features[question_ids]
        
        return question_emb