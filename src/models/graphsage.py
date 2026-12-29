import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import SAGEConv


class GraphSAGEEncoder(nn.Module):

    def __init__(
        self,
        input_dim=120,
        hidden_dim=128,
        output_dim=64,
        dropout=0.3,
    ):
        super().__init__()

        self.conv1 = SAGEConv(
            input_dim,
            hidden_dim,
            aggr="mean",
        )

        self.conv2 = SAGEConv(
            hidden_dim,
            output_dim,
            aggr="mean",
        )

        self.dropout = dropout

    def forward(self, x, edge_index):

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training,
        )

        x = self.conv2(x, edge_index)
        x = F.relu(x)

        return x