"""BR-GNN model for the 11-node MAPK/apoptosis network.

- soft_and / soft_or / soft_not: differentiable relaxations of Boolean AND, OR and
  NOT (product T-norm, probabilistic sum, 1 - x).
- calculate_logic_loss: the logic loss, a sum of the 9 rule terms, each the mean
  squared violation over the batch.
- BooleanGNN: two GCN layers, a shared sigmoid head that maps each node to a scalar
  logic state in [0, 1] (the logic bottleneck), and an MLP regressor that predicts
  the 30 drug responses from the 11 logic states only.

Standard GCN and BR-GNN use this same class; they differ only in the weight
(lambda) on the logic loss during training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


# --- Differentiable logic (T-norms) ---
def soft_and(x, y):
    return x * y

def soft_or(x, y):
    return x + y - x * y

def soft_not(x):
    return 1.0 - x

def calculate_logic_loss(h, node_names, rules):
    """
    Calculates the inconsistency between GNN activations h and Boolean rules.
    h: Tensor of shape (batch_size, num_nodes)
    """
    node_to_idx = {name: i for i, name in enumerate(node_names)}
    loss = 0
    
    # The 9 enforced rules (Table 1 of the paper):
    # BRAF: RAS & !MAPK1, RAF1: RAS & !MAPK1
    # MAP2K1: BRAF | RAF1, MAP2K2: BRAF | RAF1
    # MAPK1: MAP2K1 | MAP2K2, MAPK3: MAP2K1 | MAP2K2
    # BCL2: !TP53 & MAPK1, BAX: TP53, CASP3: BAX & !BCL2
    
    # 1. BRAF & RAF1
    h_ras = h[:, node_to_idx["RAS"]]
    h_mapk1 = h[:, node_to_idx["MAPK1"]]
    target_braf = soft_and(h_ras, soft_not(h_mapk1))
    loss += F.mse_loss(h[:, node_to_idx["BRAF"]], target_braf)
    loss += F.mse_loss(h[:, node_to_idx["RAF1"]], target_braf)
    
    # 2. MAP2K1 & MAP2K2
    h_braf = h[:, node_to_idx["BRAF"]]
    h_raf1 = h[:, node_to_idx["RAF1"]]
    target_map2k = soft_or(h_braf, h_raf1)
    loss += F.mse_loss(h[:, node_to_idx["MAP2K1"]], target_map2k)
    loss += F.mse_loss(h[:, node_to_idx["MAP2K2"]], target_map2k)
    
    # 3. MAPK1 & MAPK3
    h_map2k1 = h[:, node_to_idx["MAP2K1"]]
    h_map2k2 = h[:, node_to_idx["MAP2K2"]]
    target_mapk = soft_or(h_map2k1, h_map2k2)
    loss += F.mse_loss(h[:, node_to_idx["MAPK1"]], target_mapk)
    loss += F.mse_loss(h[:, node_to_idx["MAPK3"]], target_mapk)
    
    # 4. BAX
    h_tp53 = h[:, node_to_idx["TP53"]]
    loss += F.mse_loss(h[:, node_to_idx["BAX"]], h_tp53)
    
    # 5. BCL2
    target_bcl2 = soft_and(soft_not(h_tp53), h_mapk1)
    loss += F.mse_loss(h[:, node_to_idx["BCL2"]], target_bcl2)
    
    # 6. CASP3
    h_bax = h[:, node_to_idx["BAX"]]
    h_bcl2 = h[:, node_to_idx["BCL2"]]
    target_casp3 = soft_and(h_bax, soft_not(h_bcl2))
    loss += F.mse_loss(h[:, node_to_idx["CASP3"]], target_casp3)
    
    return loss


# --- Model architecture ---
class BooleanGNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(BooleanGNN, self).__init__()
        # Node-specific features: in_channels=2 (mutation, expression)
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        
        # Node activation head (projects to [0, 1])
        self.node_activation = nn.Sequential(
            nn.Linear(hidden_channels, 1),
            nn.Sigmoid()
        )
        
        # Regression head for IC50
        self.regressor = nn.Sequential(
            nn.Linear(11, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, out_channels)
        )

    def forward(self, x, edge_index, batch):
        # 1. GNN layers
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        
        # 2. Extract node activations (the logic bottleneck)
        # Reshape to (batch_size, num_nodes)
        h_nodes = self.node_activation(x).view(-1, 11) 
        
        # 3. Predict IC50 DIRECTLY from the logic states
        y_pred = self.regressor(h_nodes)
        
        return y_pred, h_nodes
