import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Dict, List, Tuple, Set

class JointLoss(nn.Module):
    def __init__(self, args, model):
        super().__init__()
        self.lambda_inter = args.lambda_inter
        self.lambda_prof = args.lambda_prof
        self.lambda_rec = args.lambda_rec
        self.gamma = args.gamma
        self.delta = args.delta
        self.tau = args.tau
        self.relation_mlps = nn.ModuleDict({
            'r1': nn.Linear(2 * args.embed_dim, args.embed_dim),
            'r2': nn.Linear(2 * args.embed_dim, args.embed_dim),
            'r3': nn.Linear(2 * args.embed_dim, args.embed_dim)
        })
        self.model = model

        self.to(args.device)

    def forward(self,
                embeddings: Dict[str, Tensor],
                triplets: Dict[str, List[Tuple]],
                doctor_sets: Dict[str, List[int]],
                sim_matrix: Tensor,
                exposure: Tensor,
                mu_e: Tensor
                ) -> Tuple[Tensor, Dict[str, Tensor]]:
        loss_dict = {}
        z_inter = embeddings['Z_inter']
        z_prof = embeddings['z_prof']
        z_fusion = embeddings['Z_fusion']
        weak_docs = doctor_sets['weak']
        strong_docs = doctor_sets['strong']


        rec_triplets = triplets['rec']
        l_rec_bpr = self._bpr_loss(z_fusion, rec_triplets)
        l_rec_reg = self.lambda_rec * self._model_param_norm()
        loss_dict['L_Rec'] = l_rec_bpr + l_rec_reg

        pal_pairs = triplets['pal']
        loss_dict['L_Pal'] = self._pal_loss(z_inter, z_prof, pal_pairs)

        loss_dict['L_FairD'] = self._faird_loss(z_prof, weak_docs, strong_docs, sim_matrix)
        bias_triplets = triplets['bias']
        loss_dict['L_Bias'] = self._bias_loss(z_inter, z_prof, bias_triplets)

        total_loss = sum(loss_dict.values())
        return total_loss, loss_dict

    def _bpr_loss(self, z: Tensor, triplets: List[Tuple[int, int, int]]) -> Tensor:
        if not triplets:
            return torch.tensor(0.0, device=z.device)
        loss = 0.0
        for p, d_pos, d_neg in triplets:

            if p >= z.size(0) or d_pos >= z.size(0) or d_neg >= z.size(0):
                continue
            pos_score = torch.dot(z[p], z[d_pos])
            neg_score = torch.dot(z[p], z[d_neg])
            loss -= torch.log(torch.sigmoid(pos_score - neg_score + 1e-8))
        return loss / max(len(triplets), 1)

    def _margin_ranking_loss(self, z: Tensor, relations: Dict[str, Tuple[List[Tuple], List[Tuple]]]) -> Tensor:
        total_pairs = sum(len(pos) for pos, _ in relations.values())
        if total_pairs == 0:
            return torch.tensor(0.0, device=z.device)
        loss = 0.0
        for r, (pos_pairs, neg_pairs) in relations.items():
            for (vi, vj), (vi_neg, vj_neg) in zip(pos_pairs, neg_pairs):

                if vi >= z.size(0) or vj >= z.size(0) or vi_neg >= z.size(0) or vj_neg >= z.size(0):
                    continue
                pos_score = torch.dot(z[vi], z[vj])
                neg_score = torch.dot(z[vi_neg], z[vj_neg])
                loss += F.relu(self.gamma - pos_score + neg_score)
        return loss / max(total_pairs, 1)

    def _pal_loss(self, z_inter: Tensor, z_prof: Tensor, pal_pairs: List[Tuple[int, int, int]]) -> Tensor:
        if not pal_pairs:
            return torch.tensor(0.0, device=z_inter.device)
        loss = 0.0
        for p, s, i in pal_pairs:
            if p >= z_inter.size(0) or i >= z_inter.size(0) or p >= z_prof.size(0) or i >= z_prof.size(0):
                continue
            s_sub = torch.dot(z_inter[p], z_inter[i])
            s_obj = torch.dot(z_prof[p], z_prof[i])
            loss += F.relu(s_sub - s_obj + self.delta)
        return loss / max(len(pal_pairs), 1)

    def _efl_loss(self, exposure: Tensor, mu_e: Tensor) -> Tensor:

        mu_e = mu_e.to(exposure.device)
        return torch.mean((exposure - mu_e) ** 2)

    def _faird_loss(self, z_prof: Tensor, weak_docs: List[int], strong_docs: List[int], sim_matrix: Tensor) -> Tensor:
        if not weak_docs or not strong_docs:
            return torch.tensor(0.0, device=z_prof.device)

        sim_matrix = sim_matrix.to(z_prof.device)
        doc2idx = {doc: idx for idx, doc in enumerate(weak_docs + strong_docs)}
        weak_indices = [doc2idx[dw] for dw in weak_docs if dw in doc2idx]
        strong_indices = [doc2idx[ds] for ds in strong_docs if ds in doc2idx]

        if not weak_indices or not strong_indices:
            return torch.tensor(0.0, device=z_prof.device)

        loss = 0.0
        for dw in weak_docs:
            if dw not in doc2idx:
                continue
            dw_idx = doc2idx[dw]
            sims = sim_matrix[dw_idx, strong_indices]
            weights = F.softmax(sims, dim=0)
            strong_emb = z_prof[[ds for ds in strong_docs if ds in doc2idx]]
            if strong_emb.size(0) == 0:
                continue
            strong_emb_avg = torch.sum(weights.unsqueeze(1) * strong_emb, dim=0)
            loss += torch.norm(z_prof[dw] - strong_emb_avg, p=2) ** 2
        return loss / max(len(weak_indices), 1)

    def _bias_loss(self, z_inter: Tensor, z_prof: Tensor, bias_triplets: List[Tuple[int, int]]) -> Tensor:
        if not bias_triplets:
            return torch.tensor(0.0, device=z_inter.device)
        loss = 0.0
        for pi, pk in bias_triplets:
            if pi >= z_inter.size(0) or pk >= z_inter.size(0) or pi >= z_prof.size(0):
                continue
            pos_sim = F.cosine_similarity(z_inter[pi].unsqueeze(0), z_prof[pi].unsqueeze(0), dim=-1)
            neg_sim = F.cosine_similarity(z_inter[pi].unsqueeze(0), z_inter[pk].unsqueeze(0), dim=-1)
            loss -= torch.log(
                torch.exp(pos_sim / self.tau) / (torch.exp(pos_sim / self.tau) + torch.exp(neg_sim / self.tau) + 1e-8)
            )
        return loss / max(len(bias_triplets), 1)

    def _cvc_loss(self, z_inter: Tensor, z_prof: Tensor, cvc_relations: Dict[str, List[Tuple[int, int]]]) -> Tensor:
        total_pairs = sum(len(pairs) for pairs in cvc_relations.values())
        if total_pairs == 0:
            return torch.tensor(0.0, device=z_inter.device)
        loss = 0.0
        for r, pairs in cvc_relations.items():
            mlp = self.relation_mlps[r]
            for vi, vj in pairs:

                if vi >= z_inter.size(0) or vj >= z_inter.size(0) or vi >= z_prof.size(0) or vj >= z_prof.size(0):
                    continue
                sub_cat = torch.cat([z_inter[vi], z_inter[vj]], dim=0)
                sub_rel = mlp(sub_cat)
                obj_cat = torch.cat([z_prof[vi], z_prof[vj]], dim=0)
                obj_rel = mlp(obj_cat)
                loss += torch.norm(sub_rel - obj_rel, p=2) ** 2
        return loss / max(total_pairs, 1)

    def _model_param_norm(self) -> Tensor:
        param_norm = 0.0

        for param in self.model.parameters():
            if param.requires_grad:
                param_norm += torch.norm(param, p=2) ** 2
        return param_norm











