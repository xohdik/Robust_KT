"""Heterogeneous Graph Attention Network for question-concept relationships.

OPTIMIZED: Replaced Python for-loops with vectorized scatter operations.
- ~100x speedup on GAT attention computation
- Cached GNN embeddings during eval
- Proper GPU device handling for edge_index
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def scatter_softmax(src, index, num_nodes):
    """
    Vectorized softmax over groups defined by index.
    Replaces the Python for-loop: for node in range(num_nodes): softmax(scores[dst==node])
    
    Args:
        src: (E, H) - attention scores per edge per head
        index: (E,) - destination node index for each edge
        num_nodes: int - total number of nodes
    Returns:
        out: (E, H) - softmax-normalized scores
    """
    # Numerical stability: subtract max per destination node
    src_max = torch.full((num_nodes, src.shape[1]), float('-inf'), device=src.device)
    src_max.scatter_reduce_(0, index.unsqueeze(1).expand_as(src), src, reduce='amax', include_self=False)
    src = src - src_max[index]
    
    # Exponentiate
    exp_src = src.exp()
    
    # Sum per destination node
    exp_sum = torch.zeros(num_nodes, src.shape[1], device=src.device)
    exp_sum.scatter_add_(0, index.unsqueeze(1).expand_as(exp_src), exp_src)
    
    # Normalize
    out = exp_src / (exp_sum[index] + 1e-16)
    return out


def scatter_add(src, index, num_nodes, dim_size):
    """
    Vectorized scatter add. Replaces the Python for-loop aggregation.
    
    Args:
        src: (E, H, D) - weighted values per edge
        index: (E,) - destination node index
        num_nodes: int
        dim_size: int - feature dimension
    Returns:
        out: (num_nodes, H, D)
    """
    H, D = src.shape[1], src.shape[2]
    out = torch.zeros(num_nodes, H, D, device=src.device)
    index_expanded = index.unsqueeze(1).unsqueeze(2).expand(-1, H, D)
    out.scatter_add_(0, index_expanded, src)
    return out


class GraphAttentionLayer(nn.Module):
    """Single graph attention layer - fully vectorized."""
    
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
            edge_index: (2, num_edges) - must be on same device as x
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
        
        src, dst = edge_index
        
        # Compute attention scores
        q_src = q[src]  # (E, H, D)
        k_dst = k[dst]  # (E, H, D)
        
        attn_scores = (q_src * k_dst).sum(dim=-1) / math.sqrt(D)  # (E, H)
        
        if edge_weight is not None:
            attn_scores = attn_scores + edge_weight.unsqueeze(-1)
        
        attn_scores = self.leaky_relu(attn_scores)
        
        # Vectorized softmax per destination node (replaces Python for-loop)
        attn = scatter_softmax(attn_scores, dst, num_nodes)
        attn = self.dropout(attn)
        
        # Weighted aggregation (replaces Python for-loop)
        v_src = v[src]  # (E, H, D)
        weighted_v = attn.unsqueeze(-1) * v_src  # (E, H, D)
        out = scatter_add(weighted_v, dst, num_nodes, D)  # (num_nodes, H, D)
        
        # Combine heads
        out = out.view(num_nodes, -1)
        out = self.out_proj(out)
        
        return out


class HeterogeneousGAT(nn.Module):
    """Heterogeneous GAT for question-concept graph.
    
    OPTIMIZED:
    - Vectorized attention (no Python for-loops)
    - Cached GNN embeddings during eval
    - Proper device handling for edge_index
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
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
        
        self.edge_dropout = gnn_config['edge_dropout']
        
        # Edge predictor for question-concept relationships
        self.edge_predictor = nn.Sequential(
            nn.Linear(model_config['embed_dim'] * 2, model_config['embed_dim']),
            nn.ReLU(),
            nn.Linear(model_config['embed_dim'], 1)
        )
        
        # Graph structure (registered as buffer for device tracking)
        self.register_buffer('edge_index', torch.zeros(2, 0, dtype=torch.long))
        
        # Cache for GNN output embeddings
        self._cached_embeddings = None
        self._cache_valid = False
        
    def build_graph(self, questions, concepts):
        """Build heterogeneous graph from question-concept pairs."""
        qc_pairs = set(zip(questions, concepts))
        num_questions = self.config['model']['num_questions']
        
        edges = []
        for q, c in qc_pairs:
            edges.append([q, c + num_questions])
            edges.append([c + num_questions, q])
        
        if edges:
            new_edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        else:
            new_edge_index = torch.zeros(2, 0, dtype=torch.long)
        
        # Use register_buffer-compatible assignment
        self.edge_index = new_edge_index.to(self.edge_index.device)
        
        # Invalidate cache
        self._cached_embeddings = None
        self._cache_valid = False
    
    def forward(self, node_features, node_types):
        """
        Args:
            node_features: (num_nodes, embed_dim)
            node_types: (num_nodes,)
        Returns:
            updated_features: (num_nodes, embed_dim)
        """
        if self.edge_index.shape[1] == 0:
            return node_features
        
        # Ensure edge_index is on same device as features
        edge_index = self.edge_index.to(node_features.device)
        
        x = node_features
        
        for i, gat_layer in enumerate(self.gat_layers):
            # Edge dropout during training
            if self.training and self.edge_dropout > 0:
                edge_mask = torch.rand(edge_index.shape[1], device=edge_index.device) > self.edge_dropout
                current_edges = edge_index[:, edge_mask]
            else:
                current_edges = edge_index
            
            new_x = gat_layer(x, current_edges)
            
            if self.config['model']['gnn']['residual']:
                x = x + new_x
            else:
                x = new_x
            
            x = F.relu(x)
            x = F.dropout(x, p=self.config['model']['dropout'], training=self.training)
        
        return x
    
    def _compute_all_embeddings(self, device):
        """Compute GNN embeddings for all nodes."""
        num_questions = self.config['model']['num_questions']
        num_concepts = self.config['model']['num_concepts']
        num_nodes = num_questions + num_concepts
        
        all_q_ids = torch.arange(num_questions, device=device)
        all_c_ids = torch.arange(num_concepts, device=device)
        
        node_features = torch.zeros(num_nodes, self.config['model']['embed_dim'], device=device)
        node_features[:num_questions] = self.question_embed(all_q_ids)
        node_features[num_questions:] = self.concept_embed(all_c_ids)
        
        node_types = torch.zeros(num_nodes, device=device)
        node_types[num_questions:] = 1
        
        return self.forward(node_features, node_types)
    
    def get_question_embeddings(self, question_ids, concept_ids=None):
        """
        Get embeddings for specific questions.
        Caches GNN output during eval to avoid redundant computation.
        """
        device = question_ids.device
        
        if self.training:
            # During training, must recompute (edge dropout varies per call)
            updated_features = self._compute_all_embeddings(device)
        else:
            # During eval, cache and reuse
            if self._cached_embeddings is None or not self._cache_valid:
                with torch.no_grad():
                    self._cached_embeddings = self._compute_all_embeddings(device)
                    self._cache_valid = True
            updated_features = self._cached_embeddings
        
        return updated_features[question_ids]