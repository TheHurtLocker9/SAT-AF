import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv  


class GraphFRFN(nn.Module):
    def __init__(self, dim=64, hidden_dim=128, act_layer=nn.GELU, dropout=0.0):
        super().__init__()
        self.linear1 = nn.Linear(dim, hidden_dim * 2)
        self.act = act_layer()
        self.linear2 = nn.Linear(hidden_dim, dim)

        self.dim = dim
        self.hidden_dim = hidden_dim

        self.dim_conv = dim // 4
        self.dim_untouched = dim - self.dim_conv
        self.graph_conv = GCNConv(self.dim_conv, self.dim_conv)

        self.dropout = nn.Dropout(dropout)
        self.norm_layer = nn.LayerNorm(self.dim_conv)

    def forward(self, x, edge_index):

        x1, x2 = torch.split(x, [self.dim_conv, self.dim_untouched], dim=-1)


        x1 = self.graph_conv(x1, edge_index)
        x1 = self.norm_layer(x1)  

        x = torch.cat((x1, x2), dim=-1)

        x = self.linear1(x)
        x = self.act(x)

        x_1, x_2 = x.chunk(2, dim=-1)

        gate = torch.sigmoid(x_1)
        gate = self.dropout(gate)

        x = x_2 * gate

        x = self.linear2(x)
        return x
