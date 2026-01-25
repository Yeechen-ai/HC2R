

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Dict, List, Tuple, Set, Optional
from loss.joint_loss import JointLoss


class ImprovedJointLoss(JointLoss):

    
    def __init__(self, args, model,
                 enable_l_cvc: bool = True,
                 enable_l_bias: bool = True,
                 enable_l_faird: bool = True,
                 use_improved_faird: bool = True,
                 normalize_losses: bool = True,
                 loss_weights: Optional[Dict[str, float]] = None,
                 debug_mode: bool = False):

        super().__init__(args, model)
        
        self.enable_l_cvc = enable_l_cvc
        self.enable_l_bias = enable_l_bias
        self.enable_l_faird = enable_l_faird
        self.use_improved_faird = use_improved_faird
        self.normalize_losses = normalize_losses
        self.debug_mode = debug_mode
        self.loss_weights = {
            'L_Rec': 1.0,
            'L_FairD': 1.0,
            'L_Cvc': 1.0
        }

        self.loss_history = {k: [] for k in self.loss_weights.keys()}


    def _improved_faird_loss(self, z_prof: Tensor, weak_docs: List[int],
                             strong_docs: List[int], sim_matrix: Tensor,
                             exposure: Tensor, global_to_local) -> Tensor:

        if not weak_docs or not strong_docs:
            return torch.tensor(0.0, device=z_prof.device)


        sim_matrix = sim_matrix.to(z_prof.device)
        exposure = exposure.to(z_prof.device)


        weak_indices = []
        for d in weak_docs:
            d_global = d.item() if isinstance(d, torch.Tensor) else int(d)
            if d_global in global_to_local:
                local_idx = global_to_local[d_global]
                if local_idx < z_prof.size(0):
                    weak_indices.append(local_idx)

        strong_indices = []
        for d in strong_docs:
            d_global = d.item() if isinstance(d, torch.Tensor) else int(d)
            if d_global in global_to_local:
                local_idx = global_to_local[d_global]
                if local_idx < z_prof.size(0):
                    strong_indices.append(local_idx)


        if not weak_indices or not strong_indices:
            return torch.tensor(0.0, device=z_prof.device)


        weak_embs = z_prof[weak_indices]
        strong_embs = z_prof[strong_indices]


        similarity = F.cosine_similarity(
            weak_embs.unsqueeze(1),
            strong_embs.unsqueeze(0),
            dim=-1
        )

        loss = torch.tensor(0.0, device=z_prof.device)

        for i in range(len(weak_indices)):
            pos_idx = similarity[i].argmax()
            pos_sim = similarity[i, pos_idx]
            neg_sim = similarity[i].mean()


            loss += F.relu(neg_sim - pos_sim + 0.1)

        loss = loss / max(len(weak_indices), 1)


        weak_exp_values = []
        strong_exp_values = []

        for local_idx in weak_indices:
            if local_idx < len(exposure):
                weak_exp_values.append(exposure[local_idx])

        for local_idx in strong_indices:
            if local_idx < len(exposure):
                strong_exp_values.append(exposure[local_idx])

        if weak_exp_values and strong_exp_values:
            weak_exp = torch.stack(weak_exp_values)
            strong_exp = torch.stack(strong_exp_values)


            exp_gap = strong_exp.mean() - weak_exp.mean()
            loss += F.relu(exp_gap) * 0.2

        return loss



    
    def _original_faird_loss_fixed(self, z_prof: Tensor, weak_docs: List[int],
                                    strong_docs: List[int], sim_matrix: Tensor) -> Tensor:

        if not weak_docs or not strong_docs:
            return torch.tensor(0.0, device=z_prof.device)
        
        sim_matrix = sim_matrix.to(z_prof.device)
        

        all_docs = list(weak_docs) + list(strong_docs)
        doc2idx = {}
        for idx, doc in enumerate(all_docs):
            doc_int = doc.item() if isinstance(doc, torch.Tensor) else int(doc)
            doc2idx[doc_int] = idx
        
        weak_indices = []
        for doc in weak_docs:
            doc_int = doc.item() if isinstance(doc, torch.Tensor) else int(doc)
            if doc_int in doc2idx:
                weak_indices.append(doc2idx[doc_int])
        
        strong_indices = []
        for doc in strong_docs:
            doc_int = doc.item() if isinstance(doc, torch.Tensor) else int(doc)
            if doc_int in doc2idx:
                strong_indices.append(doc2idx[doc_int])
        
        if not weak_indices or not strong_indices:
            return torch.tensor(0.0, device=z_prof.device)
        
        loss = torch.tensor(0.0, device=z_prof.device)
        count = 0
        
        for dw_doc in weak_docs:
            dw = dw_doc.item() if isinstance(dw_doc, torch.Tensor) else int(dw_doc)
            if dw not in doc2idx or dw >= z_prof.size(0):
                continue
            
            dw_idx = doc2idx[dw]
            

            valid_strong_indices = [i for i in strong_indices if i < sim_matrix.size(1)]
            if not valid_strong_indices:
                continue
            
            sims = sim_matrix[dw_idx, valid_strong_indices]
            weights = F.softmax(sims, dim=0)
            

            valid_strong_docs = []
            for ds_doc in strong_docs:
                ds = ds_doc.item() if isinstance(ds_doc, torch.Tensor) else int(ds_doc)
                if ds in doc2idx and ds < z_prof.size(0):
                    valid_strong_docs.append(ds)
            
            if not valid_strong_docs:
                continue
            
            strong_emb = z_prof[valid_strong_docs]
            strong_emb_avg = torch.sum(weights.unsqueeze(1) * strong_emb, dim=0)
            

            loss += torch.norm(z_prof[dw] - strong_emb_avg, p=2) ** 2
            count += 1
        
        return loss / max(count, 1)
    
    def forward(self, embeddings: Dict[str, Tensor],
                triplets: Dict[str, List[Tuple]],
                doctor_sets: Dict[str, List[int]],
                sim_matrix: Tensor,
                exposure: Tensor,
                mu_e: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:

        loss_dict = {}
        z_inter = embeddings['z_inter']
        z_prof = embeddings['z_prof']
        z_fusion = embeddings['Z_fusion']
        weak_docs = doctor_sets['weak']
        strong_docs = doctor_sets['strong']

        rec_triplets = triplets['rec']
        l_rec_bpr = self._bpr_loss(z_fusion, rec_triplets)
        l_rec_reg = self.lambda_rec * self._model_param_norm()


        pal_pairs = triplets['pal']
        bias_triplets = triplets['bias']
        loss_dict['L_Rec'] = 1.5 * (l_rec_bpr + l_rec_reg)+self._pal_loss(z_inter, z_prof, pal_pairs)+0.5*self._efl_loss(exposure, mu_e)+0.8*self._bias_loss(z_inter, z_prof, bias_triplets)
        

        if self.enable_l_faird:
            if self.use_improved_faird:
                loss_dict['L_FairD'] = self._improved_faird_loss(
                    z_prof, weak_docs, strong_docs, sim_matrix, exposure
                )
            else:
                loss_dict['L_FairD'] = self._original_faird_loss_fixed(
                    z_prof, weak_docs, strong_docs, sim_matrix
                )
        else:
            loss_dict['L_FairD'] = torch.tensor(0.0, device=z_prof.device)

        if self.enable_l_cvc:
            cvc_relations = triplets['cvc']
            loss_dict['L_Cvc'] = self._cvc_loss(z_inter, z_prof, cvc_relations)
        else:
            loss_dict['L_Cvc'] = torch.tensor(0.0, device=z_inter.device)
        

        for k in loss_dict:
            if k in self.loss_weights:
                loss_dict[k] = loss_dict[k] * self.loss_weights[k]
        

        if self.debug_mode:
            print("loss:", {k: f"{v.item():.4f}" for k, v in loss_dict.items()})
        

        for k, v in loss_dict.items():
            if k in self.loss_history:
                self.loss_history[k].append(v.item())
        
        total_loss = sum(loss_dict.values())
        return total_loss, loss_dict
    
    def get_loss_statistics(self) -> Dict[str, Dict[str, float]]:

        stats = {}
        for k, values in self.loss_history.items():
            if values:
                import numpy as np
                stats[k] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values)
                }
        return stats
    
    def reset_history(self):
        self.loss_history = {k: [] for k in self.loss_weights.keys()}

