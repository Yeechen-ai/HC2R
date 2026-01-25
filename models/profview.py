import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Dict, Optional
from models.layerbase import HypergraphConv


class MGAHHNLayer(nn.Module):

    def __init__(self, in_dim, hidden_dim):
        super(MGAHHNLayer, self).__init__()
        
        self.hgnn_e2 = HypergraphConv(in_dim, hidden_dim)
        self.hgnn_e3 = HypergraphConv(in_dim, hidden_dim)
        self.hgnn_e4 = HypergraphConv(in_dim, hidden_dim)
        
        self.mlp_e = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.w_e = nn.Parameter(torch.Tensor(hidden_dim // 2, 1))
        
        nn.init.xavier_uniform_(self.w_e)  

        self.residual_proj = nn.Linear(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity()
        self.fusion = nn.Linear(hidden_dim, hidden_dim)  
        self.dropout = nn.Dropout(0.2)  
        self.layer_norm = nn.LayerNorm(hidden_dim)


    def _get_num_hyperedges(self, hyperedge_index: Tensor) -> int:
        
        if hyperedge_index.numel() == 0:
            return 0
        return hyperedge_index[1].max().item() + 1  

    def _process_e3(self, z, hyperedge_index, his_cnt=None):
        
        
        if hyperedge_index.numel() == 0:
            empty_index = torch.empty((2, 0), dtype=torch.long, device=z.device)
            num_empty = self._get_num_hyperedges(empty_index)
            return self.hgnn_e3(z, empty_index, num_empty)

        
        if hyperedge_index.ndim != 2 or hyperedge_index.shape[0] != 2:
            raise ValueError(f"E3 super edge index format error, should be [2, num_connections], actual is {hyperedge_index.shape}")
        num_connections = hyperedge_index.shape[1]
        num_e3 = self._get_num_hyperedges(hyperedge_index)  

        if his_cnt is not None and len(his_cnt) > 0:
            
            his_cnt = his_cnt.to(z.device)
            if len(his_cnt) == num_e3:
                
                edge_indices = hyperedge_index[1]  
                his_cnt = his_cnt[edge_indices]  
            elif len(his_cnt) != num_connections:
                raise ValueError(f"mismatch")

            
            node_indices = hyperedge_index[0]
            edge_indices = hyperedge_index[1]

            
            messages = z[node_indices]
            weighted_messages = messages * his_cnt.unsqueeze(1)

            
            edge_agg = torch.zeros((num_e3, z.size(1)), device=z.device)
            edge_agg.scatter_add_(
                dim=0,
                index=edge_indices.unsqueeze(1).repeat(1, z.size(1)),
                src=weighted_messages
            )

            
            z_e3 = torch.zeros_like(z)
            z_e3.scatter_add_(
                dim=0,
                index=node_indices.unsqueeze(1).repeat(1, z.size(1)),
                src=edge_agg[edge_indices] * his_cnt.unsqueeze(1)
            )

            
            return self.hgnn_e3(z_e3, hyperedge_index, num_e3)
        else:
            
            return self.hgnn_e3(z, hyperedge_index, num_e3)



    def _compute_attention(self, z_list):
        
        attn_scores = []
        for z in z_list:
            c = self.mlp_e[:-1](z)
            score = torch.matmul(F.leaky_relu(c), self.w_e).squeeze(1)
            attn_scores.append(score)
        
        attn_scores = torch.stack(attn_scores, dim=1)  
        attn_weights = F.softmax(attn_scores, dim=1)
        return attn_weights

    def forward(self, z: Tensor, hyperedge_indices: Dict[str, Tensor], his_cnt=None) -> Tensor:
        
        
        e2_index = hyperedge_indices.get('E2', torch.empty((2, 0), device=z.device, dtype=torch.long))
        e3_index = hyperedge_indices.get('E3', torch.empty((2, 0), device=z.device, dtype=torch.long))
        e4_index = hyperedge_indices.get('E4', torch.empty((2, 0), device=z.device, dtype=torch.long))

        
        num_e2 = self._get_num_hyperedges(e2_index)
        z_e2 = self.hgnn_e2(z, e2_index, num_e2)
        z_e2 = F.relu(z_e2)

        z_e3 = self._process_e3(z, e3_index, his_cnt)
        z_e3 = F.relu(z_e3)

        num_e4 = self._get_num_hyperedges(e4_index)
        z_e4 = self.hgnn_e4(z, e4_index, num_e4)
        z_e4 = F.relu(z_e4)
        z_list = [z_e2, z_e3, z_e4]
        attn_weights = self._compute_attention(z_list)  
        
        z_fused = torch.sum(
            torch.stack(z_list, dim=1) * attn_weights.unsqueeze(-1),
            dim=1
        )
        z_out = self.fusion(z_fused)
        z_out = self.dropout(z_out)

        
        z_residual = self.residual_proj(z)
        z_out = self.layer_norm(z_out + z_residual)


        return z_out


class ProfessionView(nn.Module):
    

    def __init__(self, in_dim, hidden_dim, num_layers=2):
        super(ProfessionView, self).__init__()
        self.layers = nn.ModuleList([
            MGAHHNLayer(in_dim if i == 0 else hidden_dim, hidden_dim)
            for i in range(num_layers)
        ])
        
        self.fc = nn.Sequential(  
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        

    def forward(self, data) -> Tensor:

        z = getattr(data, 'x', None)

        
        hyperedge_indices = getattr(data, 'hyperedge_indices', {})
        if not isinstance(hyperedge_indices, dict):
            hyperedge_indices = {'E2': torch.empty((2, 0), device=z.device),
                                 'E3': torch.empty((2, 0), device=z.device),
                                 'E4': torch.empty((2, 0), device=z.device)}
        his_cnt = getattr(data, 'his_cnt', None)
        
        if his_cnt is None:
            his_cnt = getattr(data, 'his_cnt', None)

        
        for layer in self.layers:
            z = layer(z, hyperedge_indices, his_cnt)
            

        
        z_prof = self.fc(z)
        z_prof = F.normalize(z_prof, p=2, dim=1)  
        return z_prof

