


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from torch_geometric.utils import softmax



class GumbelSoftmax(nn.Module):
    def __init__(self, tau=0.5, hard=False, eps=1e-10):
        super().__init__()
        self.tau = tau
        self.hard = hard
        self.eps = eps

    def forward(self, logits, index):
        unique_indices = torch.unique(index)
        output = torch.zeros_like(logits)

        for idx in unique_indices:
            mask = (index == idx)
            if mask.sum() == 0:
                continue
            group_logits = logits[mask]

            gumbel_noise = -torch.log(-torch.log(torch.rand_like(group_logits) + self.eps) + self.eps)
            gumbel_logits = (group_logits + gumbel_noise) / self.tau
            group_softmax = F.softmax(gumbel_logits, dim=0)

            if self.hard:
                hard_idx = torch.argmax(group_softmax, dim=0)
                group_hard = torch.zeros_like(group_softmax)
                group_hard[hard_idx] = 1.0
                group_output = group_hard - group_softmax.detach() + group_softmax
            else:
                group_output = group_softmax
            output[mask] = group_output

        return output



class HighQualityAvgAggregationLayer(nn.Module):


    def __init__(self, in_dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.ln = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale_weight = nn.Parameter(torch.ones(2))

    def forward(self, z, hyperedge_index, node_types):
        node_indices = hyperedge_index[0]
        edge_indices = hyperedge_index[1]
        num_hyperedges = edge_indices.max().item() + 1 if edge_indices.numel() > 0 else 0
        num_nodes = z.size(0)
        device = z.device


        edge2nodes = defaultdict(list)
        for n_idx, e_idx in zip(node_indices.cpu().tolist(), edge_indices.cpu().tolist()):
            edge2nodes[e_idx].append(n_idx)
        hyperedge_emb = torch.zeros(num_hyperedges, self.hidden_dim, device=device)
        for e in edge2nodes:
            nodes_in_e = torch.tensor(edge2nodes[e], device=device)
            symptom_mask = (node_types[nodes_in_e] == 2)
            symptoms_in_e = nodes_in_e[symptom_mask]
            if len(symptoms_in_e) == 0:
                hyperedge_emb[e] = self.proj(z[nodes_in_e].mean(dim=0))
            else:
                hyperedge_emb[e] = self.proj(z[symptoms_in_e].mean(dim=0))


        global_avg = self.proj(z.mean(dim=0).unsqueeze(0)).repeat(num_nodes, 1)
        node_messages = hyperedge_emb[edge_indices]
        local_avg = torch.zeros(num_nodes, self.hidden_dim, device=device)
        local_avg.scatter_add_(0, node_indices.unsqueeze(1).expand(-1, self.hidden_dim), node_messages)
        scale_weights = F.softmax(self.scale_weight, dim=0)
        fusion_avg = scale_weights[0] * global_avg + scale_weights[1] * local_avg


        fusion_avg = self.ln(fusion_avg)
        fusion_avg = F.relu(fusion_avg)
        fusion_avg = self.dropout(fusion_avg)


        H_hat = torch.zeros_like(edge_indices, device=device, dtype=torch.float32)
        return fusion_avg, H_hat, hyperedge_emb


class SymptomSetIntraAttentionLayer(nn.Module):


    def __init__(self, in_dim, hidden_dim, dropout=0.1, tau=0.5):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.dropout = nn.Dropout(dropout)


        self.mlp_s = nn.Sequential(
            nn.Linear(in_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.gumbel_softmax = GumbelSoftmax(tau=tau)


        self.attn_proj = nn.Linear(in_dim, 1)
        self.aggregator = nn.Linear(in_dim, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.ln = nn.LayerNorm(hidden_dim)


        self.fusion_weight = nn.Parameter(torch.tensor([0.7, 0.3], dtype=torch.float32))

    def _aggregate_hyperedge_emb(self, z, node_indices, edge_indices, num_hyperedges):

        edge_counts = torch.zeros(num_hyperedges, 1, device=z.device, dtype=torch.float32)
        ones = torch.ones_like(edge_indices, dtype=torch.float32, device=z.device).unsqueeze(1)
        edge_counts.scatter_add_(0, edge_indices.unsqueeze(1), ones)
        edge_counts = edge_counts.clamp(min=1)

        hyperedge_emb = torch.zeros(num_hyperedges, z.size(1), device=z.device, dtype=torch.float32)
        hyperedge_emb.scatter_add_(0, edge_indices.unsqueeze(1).repeat(1, z.size(1)), z[node_indices])
        hyperedge_emb = hyperedge_emb / edge_counts
        return hyperedge_emb

    def _hsl_aggregate(self, z, node_indices, edge_indices, H_hat, num_nodes, num_hyperedges):


        d_v = torch.zeros(num_nodes, device=z.device, dtype=torch.float32)
        d_v.scatter_add_(0, node_indices, H_hat)
        d_v = d_v.clamp(min=1e-6)

        d_e = torch.zeros(num_hyperedges, device=z.device, dtype=torch.float32)
        d_e.scatter_add_(0, edge_indices, H_hat)
        d_e = d_e.clamp(min=1e-6)


        edge_messages = z[node_indices] * H_hat.unsqueeze(1) / d_v[node_indices].unsqueeze(1)
        hyperedge_agg = torch.zeros(num_hyperedges, z.size(1), device=z.device, dtype=torch.float32)
        hyperedge_agg.scatter_add_(0, edge_indices.unsqueeze(1).repeat(1, z.size(1)), edge_messages)


        node_messages = hyperedge_agg[edge_indices] * H_hat.unsqueeze(1) / d_e[edge_indices].unsqueeze(1)
        z_hsl = torch.zeros(num_nodes, z.size(1), device=z.device, dtype=torch.float32)
        z_hsl.scatter_add_(0, node_indices.unsqueeze(1).repeat(1, z.size(1)), node_messages)

        return F.relu(z_hsl)

    def forward(self, z, hyperedge_index, node_types):
        node_indices = hyperedge_index[0]
        edge_indices = hyperedge_index[1]
        num_hyperedges = edge_indices.max().item() + 1 if edge_indices.numel() > 0 else 0
        num_nodes = z.size(0)
        device = z.device
        hyperedge_emb_hsl = self._aggregate_hyperedge_emb(z, node_indices, edge_indices, num_hyperedges)


        node_emb = z[node_indices]
        edge_emb = hyperedge_emb_hsl[edge_indices]
        S_v_e = self.mlp_s(torch.cat([node_emb, edge_emb], dim=1)).squeeze(1)


        H_hat = self.gumbel_softmax(S_v_e, edge_indices).to(torch.float32)


        z_hsl = self._hsl_aggregate(z, node_indices, edge_indices, H_hat, num_nodes, num_hyperedges)



        edge2nodes = defaultdict(list)
        for n_idx, e_idx in zip(node_indices.cpu().tolist(), edge_indices.cpu().tolist()):
            edge2nodes[e_idx].append(n_idx)


        hyperedge_emb = torch.zeros(num_hyperedges, self.hidden_dim, device=device, dtype=torch.float32)
        for e in edge2nodes:
            nodes_in_e = torch.tensor(edge2nodes[e], device=device, dtype=torch.long)
            symptom_mask = (node_types[nodes_in_e] == 2)
            symptoms_in_e = nodes_in_e[symptom_mask]


            if len(symptoms_in_e) <= 1:
                mean_agg = z_hsl[nodes_in_e].mean(dim=0)
                hyperedge_emb[e] = self.aggregator(mean_agg)
                continue


            h_symptoms = z_hsl[symptoms_in_e]
            attn_scores = self.attn_proj(h_symptoms).squeeze(-1)
            attn_scores = torch.clamp(attn_scores, min=-10, max=10)
            attn_weights = F.softmax(attn_scores, dim=0)


            weighted_agg = (h_symptoms * attn_weights.unsqueeze(-1)).sum(dim=0)
            mean_agg = h_symptoms.mean(dim=0)
            h_e = 0.85 * weighted_agg + 0.15 * mean_agg


            h_e = self.aggregator(h_e)
            h_e = self.ln(h_e)
            h_e = self.ffn(h_e)
            hyperedge_emb[e] = self.dropout(h_e)



        node_messages = hyperedge_emb[edge_indices]
        z_base = torch.zeros(num_nodes, z.size(1), device=device, dtype=torch.float32)
        z_base.scatter_add_(0, node_indices.unsqueeze(1).expand(-1, z.size(1)), node_messages)
        z_base = F.relu(self.aggregator(z_base))


        fusion_weights = F.softmax(self.fusion_weight, dim=0)
        z_final = fusion_weights[0] * z_hsl + fusion_weights[1] * z_base

        return z_final, H_hat, hyperedge_emb

    def _aggregate_nodes(self, z, hyperedge_index, hyperedge_emb, num_nodes):

        node_indices = hyperedge_index[0]
        edge_indices = hyperedge_index[1]
        node_messages = hyperedge_emb[edge_indices]
        z_hsl = torch.zeros(num_nodes, z.size(1), device=z.device, dtype=torch.float32)
        z_hsl.scatter_add_(0, node_indices.unsqueeze(1).expand(-1, z.size(1)), node_messages)
        z_hsl = F.relu(self.aggregator(z_hsl))
        del node_messages
        return z_hsl


class SymptomInteractionAttention(nn.Module):


    def __init__(self, in_dim, dropout=0.1):
        super().__init__()
        self.W_p = nn.Linear(in_dim, in_dim)
        self.W_s = nn.Linear(2 * in_dim, in_dim)
        self.ln = nn.LayerNorm(in_dim)
        self.dropout = nn.Dropout(dropout)
        self.fusion_weight = nn.Parameter(torch.tensor([0.7, 0.3], dtype=torch.float32))


        self.hsl_weight_proj = nn.Linear(1, in_dim, dtype=torch.float32)

    def forward(self, z_hsl, hyperedge_index, H_hat, node_types, patient_mask, hyperedge_emb):
        node_indices = hyperedge_index[0]
        edge_indices = hyperedge_index[1]
        num_nodes = z_hsl.size(0)
        device = z_hsl.device
        z_attn = z_hsl.clone()


        edge2nodes = defaultdict(list)
        edge2hhat = defaultdict(list)

        H_hat_cpu = H_hat.cpu().float().tolist()
        for idx, (n_idx, e_idx) in enumerate(zip(node_indices.cpu().tolist(), edge_indices.cpu().tolist())):
            edge2nodes[e_idx].append((n_idx, e_idx))
            edge2hhat[e_idx].append(H_hat_cpu[idx])

        for e in edge2nodes:
            node_info = edge2nodes[e]
            nodes_in_e = torch.tensor([x[0] for x in node_info], device=device, dtype=torch.long)
            e_emb = hyperedge_emb[e].unsqueeze(0)
            hhat_in_e = torch.tensor(edge2hhat[e], device=device,
                                     dtype=torch.float32) if e in edge2hhat else torch.ones(len(nodes_in_e),
                                                                                            device=device,
                                                                                            dtype=torch.float32)

            patient_mask_e = patient_mask[nodes_in_e]
            symptoms_mask_e = (node_types[nodes_in_e] == 2)
            patients_in_e = nodes_in_e[patient_mask_e]
            symptoms_in_e = nodes_in_e[symptoms_mask_e]


            if len(patients_in_e) == 0 or len(symptoms_in_e) == 0:
                continue



            patient_emb = self.W_p(z_hsl[patients_in_e])


            symptom_base = z_hsl[symptoms_in_e]

            symptom_hhat_mask = torch.zeros(len(nodes_in_e), dtype=torch.bool, device=device)
            symptom_hhat_mask[symptoms_mask_e] = True
            symptom_hhat = hhat_in_e[symptom_hhat_mask]


            hhat_emb = self.hsl_weight_proj(symptom_hhat.unsqueeze(1).to(torch.float32))
            symptom_base = symptom_base * hhat_emb


            e_emb_repeat = e_emb.repeat(len(symptoms_in_e), 1)
            symptom_cat = torch.cat([symptom_base, e_emb_repeat], dim=1)
            symptom_emb = self.W_s(symptom_cat)


            attn_scores = torch.matmul(patient_emb, symptom_emb.T) / torch.sqrt(
                torch.tensor(z_hsl.size(1), device=device, dtype=torch.float32))
            attn_scores = torch.clamp(attn_scores, min=-10, max=10)
            attn_weights = F.softmax(attn_scores, dim=1)


            attn_agg = torch.matmul(attn_weights, z_hsl[symptoms_in_e])
            avg_agg = z_hsl[symptoms_in_e].mean(dim=0).unsqueeze(0).repeat(len(patients_in_e), 1)
            fusion_weights = F.softmax(self.fusion_weight, dim=0)
            final_agg = fusion_weights[0] * attn_agg + fusion_weights[1] * avg_agg
            z_attn[patients_in_e] = F.relu(final_agg)


        del edge2nodes, edge2hhat, symptom_cat, e_emb_repeat
        torch.cuda.empty_cache()

        return z_attn


class InteractiveView(nn.Module):


    def __init__(self, in_dim, hidden_dim, num_layers=2, tau=0.5, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers

        self.hs_layers = nn.ModuleList([
            SymptomSetIntraAttentionLayer(in_dim if i == 0 else hidden_dim, hidden_dim, dropout, tau)
            for i in range(num_layers)
        ])

        self.attn_layers = nn.ModuleList([
            SymptomInteractionAttention(hidden_dim, dropout)
            for _ in range(num_layers)
        ])
        self.fc = nn.Linear(hidden_dim, hidden_dim, dtype=torch.float32)

    def forward(self, data):

        z = data.x.to(torch.float32)
        hyperedge_index = data.hyperedge_index
        node_types = data.node_types
        patient_mask = data.patient_mask

        for layer_idx in range(self.num_layers):

            z_hsl, H_hat, hyperedge_emb = self.hs_layers[layer_idx](z, hyperedge_index, node_types)

            z = self.attn_layers[layer_idx](z_hsl, hyperedge_index, H_hat, node_types, patient_mask, hyperedge_emb)

        z_inter = self.fc(z)
        z_inter = F.normalize(z_inter, p=2, dim=1)
        return z_inter
