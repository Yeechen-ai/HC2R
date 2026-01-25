import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
import math


class GumbelSoftmax(nn.Module):


    def __init__(self, tau=1.0, hard=False, dim=-1):
        super().__init__()
        self.tau = tau
        self.hard = hard
        self.dim = dim

    def forward(self, logits, tau=None):
        tau = tau if tau is not None else self.tau
        gumbels = -torch.empty_like(logits).exponential_().log()
        gumbels = (logits + gumbels) / tau
        y_soft = gumbels.softmax(self.dim)

        if self.hard:

            index = y_soft.max(self.dim, keepdim=True)[1]
            y_hard = torch.zeros_like(logits).scatter_(self.dim, index, 1.0)

            return (y_hard - y_soft).detach() + y_soft
        else:
            return y_soft


class HypergraphConv(MessagePassing):


    def __init__(self, in_channels, out_channels, use_attention=False,
                 heads=1, concat=True, negative_slope=0.2, dropout=0.0, bias=True,
                 aggregation='mean'):
        super().__init__(aggr='add', flow='source_to_target')

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_attention = use_attention
        self.aggregation = aggregation

        if use_attention:
            self.heads = heads
            self.concat = concat
            self.negative_slope = negative_slope
            self.dropout = dropout

            self.att = Parameter(torch.Tensor(1, heads, 2 * out_channels // heads))


        self.lin = nn.Linear(in_channels, out_channels)


        if bias:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):

        nn.init.xavier_uniform_(self.lin.weight)
        if self.use_attention:
            nn.init.xavier_uniform_(self.att)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def _normalize_hyperedge_index(self, hyperedge_index, device, source="Unknown"):


        original_shape = hyperedge_index.shape if hasattr(hyperedge_index, 'shape') else "unknown"
        original_ndim = hyperedge_index.ndim if hasattr(hyperedge_index, 'ndim') else "unknown"


        if hyperedge_index is not None and (hyperedge_index.ndim != 2 or hyperedge_index.shape[0] != 2):
            import inspect

            stack = inspect.stack()
            caller_info = f"{stack[1].filename} line{stack[1].lineno}" if len(stack) > 1 else "unknown"
            print(f"{caller_info}")



        if hyperedge_index is None:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        if hyperedge_index.ndim == 0 or hyperedge_index.numel() == 0:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        if hyperedge_index.ndim == 1:
            try:
                return hyperedge_index.reshape(2, -1)
            except:
                return torch.empty((2, 0), dtype=torch.long, device=device)
        if hyperedge_index.ndim == 2 and hyperedge_index.shape[0] != 2:
            if hyperedge_index.shape[1] == 2:
                return hyperedge_index.t()
            else:
                return torch.empty((2, 0), dtype=torch.long, device=device)
        return hyperedge_index


    def forward(self, x, hyperedge_index, num_hyperedges):


        hyperedge_index = self._normalize_hyperedge_index(hyperedge_index, x.device,source="HypergraphConv")

        if hyperedge_index.ndim != 2 or hyperedge_index.shape[0] != 2:
            print(f"warning：original shape={hyperedge_index.shape}")
            hyperedge_index = torch.empty((2, 0), dtype=torch.long, device=x.device)


        if hyperedge_index.numel() == 0:
            out = self.lin(x)
            if self.bias is not None:
                out += self.bias
            return F.relu(out)


        x = self.lin(x)


        hyperedge_feats = []
        for e in range(num_hyperedges):
            mask = (hyperedge_index[1] == e)
            nodes_in_he = hyperedge_index[0, mask]
            if len(nodes_in_he) == 0:
                hyperedge_feats.append(torch.zeros(x.size(1), device=x.device))
            else:
                if self.aggregation == 'mean':
                    he_feat = torch.mean(x[nodes_in_he], dim=0)
                elif self.aggregation == 'sum':
                    he_feat = torch.sum(x[nodes_in_he], dim=0)
                elif self.aggregation == 'max':
                    he_feat = torch.max(x[nodes_in_he], dim=0)[0]
                else:
                    he_feat = torch.mean(x[nodes_in_he], dim=0)
            hyperedge_feats.append(he_feat)
        hyperedge_feats = torch.stack(hyperedge_feats, dim=0)


        edge_index = hyperedge_index
        edge_weight = torch.ones(edge_index.size(1), device=x.device)


        out = self.propagate(edge_index, x=x, edge_weight=edge_weight,
                             hyperedge_feats=hyperedge_feats, num_hyperedges=num_hyperedges)


        if self.bias is not None:
            out += self.bias

        return F.relu(out)

    def message(self, x_j, edge_weight, hyperedge_feats, num_hyperedges):


        if self.use_attention:

            x_j = x_j.view(-1, self.heads, self.out_channels // self.heads)
            x_i = x_j


            alpha = (torch.cat([x_i, x_j], dim=-1) * self.att).sum(dim=-1)
            alpha = F.leaky_relu(alpha, self.negative_slope)
            alpha = softmax(alpha, dim=0)


            alpha = F.dropout(alpha, p=self.dropout, training=self.training)


            out = x_j * alpha.view(-1, self.heads, 1)


            if self.concat:
                out = out.view(-1, self.out_channels)
            else:
                out = out.mean(dim=1)

            return out * edge_weight.view(-1, 1)
        else:
            return x_j * edge_weight.view(-1, 1)

    def update(self, aggr_out):

        return aggr_out


class HeterogeneousHypergraphAttention(nn.Module):


    def __init__(self, in_channels, out_channels, num_node_types, num_edge_types,
                 heads=1, concat=True, dropout=0.1):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_node_types = num_node_types
        self.num_edge_types = num_edge_types
        self.heads = heads
        self.concat = concat


        self.node_type_lins = nn.ModuleList([
            nn.Linear(in_channels, out_channels // heads)
            for _ in range(num_node_types)
        ])


        self.edge_type_atts = nn.ModuleList([
            nn.Linear(2 * (out_channels // heads), 1)
            for _ in range(num_edge_types)
        ])


        self.dropout = nn.Dropout(dropout)


        if concat:
            self.out_lin = nn.Linear(out_channels, out_channels)
        else:
            self.out_lin = nn.Linear(out_channels // heads, out_channels)

    def forward(self, x, hyperedge_index, hyperedge_types, node_types):

        num_nodes = x.size(0)
        num_edges = hyperedge_index.size(1)


        node_embeddings = []
        for i in range(self.num_node_types):
            mask = (node_types == i)
            if mask.sum() > 0:
                transformed = self.node_type_lins[i](x[mask])
                node_embeddings.append(transformed)
            else:
                node_embeddings.append(torch.zeros(0, self.out_channels // self.heads, device=x.device))


        x_transformed = torch.zeros(num_nodes, self.out_channels // self.heads, device=x.device)
        ptr = 0
        for i in range(self.num_node_types):
            mask = (node_types == i)
            count = mask.sum()
            if count > 0:
                x_transformed[mask] = node_embeddings[i]


        heads_out = []
        for head in range(self.heads):

            x_head = x_transformed


            alpha = []
            for i in range(num_edges):
                node_idx = hyperedge_index[0, i]
                edge_idx = hyperedge_index[1, i]
                edge_type = hyperedge_types[edge_idx]


                node_feat = x_head[node_idx]
                edge_feat = x_head[node_idx]


                att_input = torch.cat([node_feat, edge_feat], dim=-1)
                att_score = self.edge_type_atts[edge_type](att_input)
                alpha.append(att_score)


            alpha = torch.cat(alpha, dim=0).view(-1, 1)
            alpha = F.softmax(alpha, dim=0)
            alpha = self.dropout(alpha)


            out = torch.zeros_like(x_head)
            for i in range(num_edges):
                node_idx = hyperedge_index[0, i]
                out[node_idx] += alpha[i] * x_head[node_idx]

            heads_out.append(out)


        if self.concat:
            out = torch.cat(heads_out, dim=-1)
        else:
            out = torch.mean(torch.stack(heads_out), dim=0)


        out = self.out_lin(out)
        return out


class HyperedgeAttentionLayer(nn.Module):


    def __init__(self, in_channels, hidden_channels=64):
        super().__init__()

        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.fc2 = nn.Linear(hidden_channels, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, hyperedge_index, num_hyperedges):


        hyperedge_index = self._normalize_hyperedge_index(hyperedge_index, x.device, source="HyperedgeAttentionLayer")


        hyperedge_feats = []
        for e in range(num_hyperedges):

            mask = (hyperedge_index[1] == e)
            nodes_in_he = hyperedge_index[0, mask]

            if len(nodes_in_he) == 0:

                hyperedge_feats.append(torch.zeros(x.size(1), device=x.device))
            else:

                he_feat = torch.mean(x[nodes_in_he], dim=0)
                hyperedge_feats.append(he_feat)


        hyperedge_feats = torch.stack(hyperedge_feats, dim=0)
        out = self.fc1(hyperedge_feats)
        out = self.relu(out)
        out = self.dropout(out)
        hyperedge_weights = self.fc2(out).squeeze(1)


        if hyperedge_weights.sum() == 0:
            return hyperedge_weights
        hyperedge_weights = F.softmax(hyperedge_weights, dim=0)
        return hyperedge_weights


    def _normalize_hyperedge_index(self, hyperedge_index, device, source="Unknown"):


        original_shape = hyperedge_index.shape if hasattr(hyperedge_index, 'shape') else "unknown"
        original_ndim = hyperedge_index.ndim if hasattr(hyperedge_index, 'ndim') else "unknown"


        if hyperedge_index is not None and (hyperedge_index.ndim != 2 or hyperedge_index.shape[0] != 2):
            import inspect
            stack = inspect.stack()
            caller_info = f"{stack[1].filename} line{stack[1].lineno}" if len(stack) > 1 else "unknown"
            print(f"{caller_info}")



        if hyperedge_index is None:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        if hyperedge_index.ndim == 0 or hyperedge_index.numel() == 0:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        if hyperedge_index.ndim == 1:
            try:
                return hyperedge_index.reshape(2, -1)
            except:
                return torch.empty((2, 0), dtype=torch.long, device=device)
        if hyperedge_index.ndim == 2 and hyperedge_index.shape[0] != 2:
            if hyperedge_index.shape[1] == 2:
                return hyperedge_index.t()
            else:
                return torch.empty((2, 0), dtype=torch.long, device=device)
        return hyperedge_index