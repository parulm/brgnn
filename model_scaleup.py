"""BR-GNN model for the 2,000-node co-expression graph.

ScaledBooleanGNN has the same structure as the 11-node model (model_11node.py):
two GCN layers, a shared sigmoid head giving each node a scalar logic state in
[0, 1], and an MLP regressor (num_nodes -> 128 -> 30 drugs) that takes all node
logic states as its only input. The masked logic loss over the 11 anchor nodes
and the graph construction are in experiments/common_scaleup.py and
experiments/item_B_leakage_safe_graph.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class ScaledBooleanGNN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_nodes):
        super(ScaledBooleanGNN, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.num_nodes = num_nodes
        
        self.node_activation = nn.Sequential(
            nn.Linear(hidden_channels, 1),
            nn.Sigmoid()
        )
        
        # The regressor takes the num_nodes logic states as its only input.
        self.regressor = nn.Sequential(
            nn.Linear(num_nodes, 128),
            nn.ReLU(),
            nn.Linear(128, out_channels)
        )

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        
        # 1. Project to [0, 1] logic states
        # Shape: (batch_size * num_nodes, 1) -> (batch_size, num_nodes)
        h_nodes = self.node_activation(x).view(-1, self.num_nodes)
        
        # 2. Predict IC50 DIRECTLY from the logic states
        y_pred = self.regressor(h_nodes)
        
        return y_pred, h_nodes


# Differentiable logic (same operators as model_11node.py)
def soft_and(x, y): return x * y
def soft_or(x, y): return x + y - x * y
def soft_not(x): return 1 - x
