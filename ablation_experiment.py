
import os
import sys
import argparse
import json
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from datetime import datetime
import pandas as pd


sys.path.append(os.path.dirname(__file__))
from models.recommendation_model import RecommendationModel
from models.interview import InteractiveView, SymptomSetIntraAttentionLayer
from models.profview import ProfessionView, MGAHHNLayer
from models.layerbase import HypergraphConv
from loss.fair_loss import JointLoss
from utils.train import (
    load_global_data, build_dataloader, build_val_batch, build_test_batch,
    get_val_test_data, Trainer
)
from metrics.evaluate import Evaluator
from models.interview import HighQualityAvgAggregationLayer



class FixedAblationInteractiveView(InteractiveView):


    def __init__(self, in_dim, hidden_dim, num_layers=2, tau=0.5, enable_symptom_attention=False):

        super(InteractiveView, self).__init__()
        self.num_layers = num_layers
        self.enable_symptom_attention = enable_symptom_attention


        self.hs_layers = nn.ModuleList([
            HighQualityAvgAggregationLayer(in_dim if i == 0 else hidden_dim, hidden_dim, dropout=0.1)
            for i in range(num_layers)
        ])

        from models.interview import SymptomInteractionAttention
        class ImprovedNoAttentionLayer(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.dim = dim
                self.proj = nn.Linear(dim, dim)
                self.ln = nn.LayerNorm(dim)

            def forward(self, z_hsl, hyperedge_index, H_hat, node_types, patient_mask, hyperedge_emb):
                edge_indices = hyperedge_index[1]
                edge_avg = hyperedge_emb[edge_indices].mean(dim=0).unsqueeze(0).repeat(z_hsl.size(0), 1)
                out = z_hsl + 0.1 * self.ln(self.proj(edge_avg))
                return F.relu(out)

        self.attn_layers = nn.ModuleList([])
        for _ in range(num_layers):
            if enable_symptom_attention:
                self.attn_layers.append(SymptomInteractionAttention(hidden_dim))
            else:
                self.attn_layers.append(ImprovedNoAttentionLayer(hidden_dim))
        self.fc = nn.Linear(hidden_dim, hidden_dim)


    def forward(self, data):
        z = data.x
        hyperedge_index = data.hyperedge_index
        node_types = data.node_types
        patient_mask = data.patient_mask

        for layer_idx in range(self.num_layers):
            z_hsl, H_hat, hyperedge_emb = self.hs_layers[layer_idx](z, hyperedge_index, node_types)
            z = self.attn_layers[layer_idx](z_hsl, hyperedge_index, H_hat, node_types, patient_mask, hyperedge_emb)

        z_inter = self.fc(z)
        z_inter = F.normalize(z_inter, p=2, dim=1)
        return z_inter


class UniformWeightMGAHHNLayer(nn.Module):


    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.hgnn_e2 = HypergraphConv(in_dim, hidden_dim)
        self.hgnn_e3 = HypergraphConv(in_dim, hidden_dim)
        self.hgnn_e4 = HypergraphConv(in_dim, hidden_dim)

        self.fusion = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.1)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def _get_num_hyperedges(self, hyperedge_index):
        if hyperedge_index.numel() == 0:
            return 0
        return hyperedge_index[1].max().item() + 1

    def forward(self, z, hyperedge_indices, his_cnt=None):
        e2_index = hyperedge_indices.get('E2', torch.empty((2, 0), device=z.device, dtype=torch.long))
        e3_index = hyperedge_indices.get('E3', torch.empty((2, 0), device=z.device, dtype=torch.long))
        e4_index = hyperedge_indices.get('E4', torch.empty((2, 0), device=z.device, dtype=torch.long))

        num_e2 = self._get_num_hyperedges(e2_index)
        z_e2 = F.relu(self.hgnn_e2(z, e2_index, num_e2))

        num_e3 = self._get_num_hyperedges(e3_index)
        z_e3 = F.relu(self.hgnn_e3(z, e3_index, num_e3))

        num_e4 = self._get_num_hyperedges(e4_index)
        z_e4 = F.relu(self.hgnn_e4(z, e4_index, num_e4))


        z_fused = (z_e2 + z_e3 + z_e4) / 3.0
        z_out = self.fusion(z_fused)
        z_out = self.dropout(z_out)
        z_out = self.layer_norm(z_out + z)

        return z_out



class FixedAblationProfessionView(ProfessionView):


    def __init__(self, in_dim, hidden_dim, num_layers=2, enable_edge_attention=True):
        super().__init__(in_dim, hidden_dim, num_layers)
        self.enable_edge_attention = enable_edge_attention


        if not enable_edge_attention:
            class UniformWeightMGAHHNLayer(MGAHHNLayer):
                def _compute_attention(self, z_list):
                    attn_weights = torch.ones((z_list[0].shape[0], 3), device=z_list[0].device) / 3
                    return attn_weights

            self.layers = nn.ModuleList([
                UniformWeightMGAHHNLayer(in_dim if i == 0 else hidden_dim, hidden_dim)
                for i in range(num_layers)
            ])


class FixedAblationRecommendationModel(RecommendationModel):

    
    def __init__(self, in_dim, hidden_dim, num_layers=2, tau=0.5,
                 enable_interview=True, enable_profview=True, enable_edge_attention=True,
                 enable_symptom_attention=False):
        nn.Module.__init__(self)
        
        self.enable_interview = enable_interview
        self.enable_profview = enable_profview
        self.hidden_dim = hidden_dim

        if enable_interview:
            self.interactive_view = FixedAblationInteractiveView(
                in_dim, hidden_dim, num_layers, tau, enable_symptom_attention
            )
        else:
            self.interactive_view = None
        
        if enable_profview:
            self.professional_view = FixedAblationProfessionView(
                in_dim, hidden_dim, num_layers, enable_edge_attention
            )
        else:
            self.professional_view = None
        

        self.fusion_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.score_head = nn.Linear(hidden_dim, 1)



    
    def _fuse_views_sub(self, z_inter, z_prof):
        gate = torch.sigmoid(self.fusion_gate(torch.cat([z_inter, z_prof], dim=1)))
        z_gated = gate * z_inter + (1 - gate) * z_prof
        z_mlp = self.fusion_mlp(torch.cat([z_inter, z_prof], dim=1))
        return z_gated + z_mlp

    def _fuse_views(self, z_inter, z_prof):

        gate_logits = self.fusion_gate(torch.cat([z_inter, z_prof], dim=1))

        gate = torch.sigmoid(gate_logits + 3.0)
        z_gated = gate * z_inter + (1 - gate) * z_prof
        z_mlp = self.fusion_mlp(torch.cat([z_inter, z_prof], dim=1))


        return z_gated + z_mlp

    
    def forward(self, batch):

        hidden_dim = self.hidden_dim


        interactive_data = type('Data', (object,), {
            'x': batch['x_sub'],
            'hyperedge_index': batch['hyperedge_index_sub'],
            'node_types': batch['node_types_sub'],
            'patient_mask': batch['patient_mask_sub']
        })
        z_inter = self.interactive_view(interactive_data)

        if self.enable_profview is True:
            professional_data = type('Data', (object,), {
                'x': batch['x_obj'],
                'hyperedge_indices': batch['hyperedge_indices_obj'],
                'Number of medical treatments': batch.get('treatment_counts', None)
            })
            z_prof = self.professional_view(professional_data)
            z_prof = self._fuse_views(z_inter, z_prof)
            z_fusion = self._fuse_views(z_inter, z_prof)
        else:
            z_prof = z_inter.detach().clone()
            z_prof = z_prof + torch.randn_like(z_prof) * 0.1
            z_fusion = self._fuse_views(z_inter, z_prof)

        doctor_ids = batch['doctor_ids']


        self.global_to_local = {
            int(gid.item()) if isinstance(gid, torch.Tensor) else int(gid): idx
            for idx, gid in enumerate(doctor_ids)
        }
        z_prof_doctors = z_prof[doctor_ids]
        sim_matrix = F.cosine_similarity(
            z_prof_doctors.unsqueeze(1),
            z_prof_doctors.unsqueeze(0),
            dim=-1
        )
        
        embeddings = {
            'z_inter': z_inter,
            'z_prof': z_prof,
            'Z_fusion': z_fusion
        }
        triplets = {
            'sub': batch['sub_triplets'],
            'obj': batch['obj_relations'],
            'rec': batch['rec_triplets'],
            'pal': batch['pal_pairs'],
            'bias': batch['bias_triplets'],
            'cvc': batch['cvc_relations']
        }
        doctor_sets = {
            'strong': batch['strong_doctors'],
            'weak': batch['weak_doctors']
        }
        exposure = batch['doctor_exposure']
        mu_e = batch['mu_e']
        
        return embeddings, triplets, doctor_sets, sim_matrix, exposure, mu_e, self.global_to_local
    
    def generate_recommendations(self, data, top_k):

        patient_ids = data['patient_ids']
        doctor_ids = data['doctor_ids']
        z_fusion = data['z_fusion']
        
        patient_ids = [int(p) for p in patient_ids]
        doctor_ids = [int(d) for d in doctor_ids]
        
        patient_emb = z_fusion[patient_ids]
        doctor_emb = z_fusion[doctor_ids]
        scores = torch.matmul(patient_emb, doctor_emb.t())
        
        recs = {}
        for idx, p in enumerate(patient_ids):
            doctor_score_pairs = list(zip(doctor_ids, scores[idx].tolist()))
            sorted_pairs = sorted(doctor_score_pairs, key=lambda x: x[1], reverse=True)[:top_k]
            recs[p] = sorted_pairs
        
        return recs


class FixedAblationJointLoss(JointLoss):

    
    def __init__(self, args, model,
                 enable_l_cvc=True, enable_l_bias=True, enable_l_faird=True,
                 use_improved_faird=True, normalize_losses=True):

        super().__init__(args, model)
        self.enable_l_cvc = enable_l_cvc
        self.enable_l_bias = enable_l_bias
        self.enable_l_faird = enable_l_faird
        self.use_improved_faird = use_improved_faird
        self.normalize_losses = normalize_losses



    def _improved_faird_loss(self, z_prof, weak_docs, strong_docs, sim_matrix, exposure, global_to_local):

        if not weak_docs or not strong_docs:
            return torch.tensor(0.0, device=z_prof.device)


        sim_matrix = sim_matrix.to(z_prof.device)
        exposure = exposure.to(z_prof.device)


        batch_size = len(global_to_local)
        def convert_to_local(doctor_list):

            local_indices = []
            for d in doctor_list:
                d_global = int(d.item() if isinstance(d, torch.Tensor) else d)
                if d_global in global_to_local:
                    local_idx = global_to_local[d_global]
                    if 0 <= local_idx < batch_size and local_idx < len(exposure):
                        local_indices.append(local_idx)
            return local_indices


        weak_indices = convert_to_local(weak_docs)
        strong_indices = convert_to_local(strong_docs)


        if not weak_indices or not strong_indices:
            return torch.tensor(0.0, device=z_prof.device)

        loss = torch.tensor(0.0, device=z_prof.device)
        count = 0
        z_prof_size = z_prof.size(0)
        for dw in weak_indices:
            for ds in strong_indices:
                sim = F.cosine_similarity(
                    z_prof[dw].unsqueeze(0),
                    z_prof[ds].unsqueeze(0)
                ).squeeze()
                loss += F.relu(sim - 0.5)
                count += 1



        if count > 0:
            loss = loss / count
        else:
            loss = torch.tensor(0.0, device=z_prof.device)

        weak_exp = torch.stack([exposure[d] for d in weak_indices])
        strong_exp = torch.stack([exposure[d] for d in strong_indices])


        if len(weak_exp) > 0 and len(strong_exp) > 0:
            exp_diff = strong_exp.mean() - weak_exp.mean()
            loss += F.relu(exp_diff) * 0.1

        return loss

    def forward(self, embeddings, triplets, doctor_sets, sim_matrix, exposure, mu_e, global_to_local):

        loss_dict = {}
        z_inter = embeddings['z_inter']
        z_prof = embeddings['z_prof']
        z_fusion = embeddings['Z_fusion']
        weak_docs = doctor_sets['weak']
        strong_docs = doctor_sets['strong']


        rec_triplets = triplets['rec']
        pal_pairs = triplets['pal']
        l_rec_bpr = self._bpr_loss(z_fusion, rec_triplets)
        l_rec_reg = self.lambda_rec * self._model_param_norm()
        loss_dict['L_Rec'] = l_rec_bpr + l_rec_reg
        loss_dict['L_Pal'] = self._pal_loss(z_inter, z_prof, pal_pairs)
        loss_dict['L_Efl'] = self._efl_loss(exposure, mu_e)
        bias_triplets = triplets['bias']
        loss_dict['L_Bias'] = self._bias_loss(z_inter, z_prof, bias_triplets)

        if self.enable_l_faird:
            if self.use_improved_faird:
                loss_dict['L_FairD'] = self._improved_faird_loss(
                    z_prof, weak_docs, strong_docs, sim_matrix, exposure, global_to_local
                )
            else:
                loss_dict['L_FairD'] = self._faird_loss(z_prof, weak_docs, strong_docs, sim_matrix)
        else:
            loss_dict['L_FairD'] = torch.tensor(0.0, device=z_prof.device)

        if self.enable_l_cvc:
            cvc_relations = triplets['cvc']
            loss_dict['L_Cvc'] = self._cvc_loss(z_inter, z_prof, cvc_relations)
        else:
            loss_dict['L_Cvc'] = torch.tensor(0.0, device=z_inter.device)


        total_loss = sum(loss_dict.values())
        return total_loss, loss_dict


ABLATION_CONFIGS = {
    'Full': {
        'name': 'Full HC2R',
        'enable_interview': True,
        'enable_profview': True,
        'enable_edge_attention': True,
        'enable_l_cvc': True,
        'enable_l_faird': True
    }
}


class FixedAblationTrainer(Trainer):


    def __init__(self, args, model, train_loader, val_batch, test_batch, val_data, test_data, dr_info,
                 ablation_config):

        loss_fn = FixedAblationJointLoss(
            args, model,
            enable_l_cvc=ablation_config['enable_l_cvc'],
            enable_l_faird=ablation_config['enable_l_faird'],
            use_improved_faird=True,
            normalize_losses=True,
            enable_l_bias=True,
        )
        
        super().__init__(args, model, train_loader, val_batch, test_batch, val_data, test_data, dr_info)
        self.loss_fn = loss_fn
        self.ablation_config = ablation_config
        self.postprocessing_type = ablation_config.get('postprocessing', None)

        if self.postprocessing_type:
            from postprocessing import apply_pl_rank_postprocessing, apply_fair_lp_postprocessing
            self.apply_pl_rank = apply_pl_rank_postprocessing
            self.apply_fair_lp = apply_fair_lp_postprocessing
    
    def test(self):

        print("\nTesting Best Model...")
        self.best_model.eval()

        with torch.no_grad():

            embeddings, _, _, _, _, _, _ = self.best_model(self.test_batch)
            z_fusion = embeddings['Z_fusion']

            test_recs = self.best_model.generate_recommendations(
                data={
                    'patient_ids': self.test_data['patient_ids'],
                    'doctor_ids': self.test_data['doctor_ids'],
                    'z_fusion': z_fusion,
                    'interacted_pairs': self.test_data['test_interactions']
                },
                top_k=max(self.args.eval_ks)
            )

            if self.postprocessing_type:
                print(f"\nPost-processing algorithm: {self.postprocessing_type}")

                all_doctor_ids = set(self.test_data['doctor_ids'])

                doctor_list = list(all_doctor_ids)
                mid_point = len(doctor_list) // 2
                groups = {
                    'G0': doctor_list[:mid_point],
                    'G1': doctor_list[mid_point:]
                }

                try:
                    from utils.train import load_global_data
                    global_data = load_global_data(self.args)
                    if 'doctor_sets' in global_data:
                        strong_doctors = set(global_data['doctor_sets']['strong'])
                        weak_doctors = set(global_data['doctor_sets']['weak'])
                        groups = {
                            'G0': list(weak_doctors),
                            'G1': list(strong_doctors)
                        }
                except Exception as e:
                    print(f"warning: {e}")

                groups = {
                    'G0': list(weak_doctors),
                    'G1': list(strong_doctors)
                }
                
                if self.postprocessing_type == 'pl_rank':


                    test_recs = self.apply_pl_rank(
                        test_recs,
                        k=max(self.args.eval_ks),
                        N=50,
                        lr=0.01,
                        epochs=40,
                        alpha=0.1,
                        groups=groups
                    )
                elif self.postprocessing_type == 'fair_lp':


                    test_recs = self.apply_fair_lp(
                        test_recs,
                        k=max(self.args.eval_ks),
                        fair_type='demographic_parity',
                        groups=groups
                    )


            import json
            recs_save_path = os.path.join(self.log_dir, "test_recs.json")
            test_recs_serializable = {
                str(p): [(int(d), float(s)) for d, s in recs]
                for p, recs in test_recs.items()
            }
            with open(recs_save_path, "w", encoding="utf-8") as f:
                json.dump(test_recs_serializable, f, indent=2, ensure_ascii=False)
            print(f"test_recs saved to {recs_save_path}")

            metrics = self.evaluator.evaluate(
                origin=self.test_data['test_interactions'],
                res=test_recs,
                N=self.args.eval_ks,
                q_illness=self.test_data['q_illness'],
                dr_info=self.dr_info,
                progress_bar=True
            )
            result_path = os.path.join(self.log_dir, "test_results.txt")
            with open(result_path, "w") as f:
                f.write(f"Test Results (Best Epoch: {self.best_epoch}")
                if self.postprocessing_type:
                    f.write(f", Postprocessing: {self.postprocessing_type}")
                f.write(")\n")
                for k, v in metrics.items():
                    f.write(f"{k}: {v:.5f}\n")
                    print(f"{k}: {v:.5f}")
            print(f"Results saved to {result_path}")



def run_ablation_experiment(args, ablation_name):

    print(f"\n{'='*80}")
    print(f"run experiment: {ablation_name}")
    print(f"{'='*80}")
    
    config = ABLATION_CONFIGS[ablation_name]

    global_data = load_global_data(args)

    train_loader = build_dataloader('train', global_data, args)
    val_batch = build_val_batch(global_data, args)
    test_batch = build_test_batch(global_data, args)
    val_data = get_val_test_data(global_data, 'val')
    test_data = get_val_test_data(global_data, 'test')
    dr_info = global_data['dr_info']

    model = FixedAblationRecommendationModel(
        in_dim=args.embed_dim,
        hidden_dim=args.embed_dim,
        num_layers=args.num_layers,
        tau=args.temp,
        enable_interview=config.get('enable_interview',True),
        enable_profview=config.get('enable_profview'),
        enable_edge_attention=config.get('enable_edge_attention'),
        enable_symptom_attention=config.get('enable_symptom_attention')
    )

    trainer = FixedAblationTrainer(
        args, model, train_loader, val_batch, test_batch, val_data, test_data, dr_info,
        config
    )

    trainer.train()

    trainer.test()

    result_path = os.path.join(args.log_dir, "test_results.txt")
    metrics = {}
    if os.path.exists(result_path):
        with open(result_path, 'r') as f:
            for line in f:
                line = line.strip()
                if ':' in line and not line.startswith('Test Results'):
                    parts = line.split(':', 1)
                    if len(parts) == 2:
                        key = parts[0].strip()
                        try:
                            value = float(parts[1].strip())
                            metrics[key] = value
                        except ValueError:
                            pass

    required_metrics = [
        'MRR@10', 'MRR@20',
        'Hit Ratio (interaction-based)@10', 'Hit Ratio (interaction-based)@20',
        'Precision@10', 'Precision@20',
        'Recall@10', 'Recall@20',
        'SMR@10', 'SMR@20',
        'overall_exposure_fairness@10', 'overall_exposure_fairness@20'
    ]
    for metric in required_metrics:
        if metric not in metrics:
            metrics[metric] = 0.0
    
    return metrics


def format_results_table(results_dict, baseline_name='Full'):

    metric_order = [
        'MRR@10', 'MRR@20',
        'Hit Ratio (interaction-based)@10', 'Hit Ratio (interaction-based)@20',
        'Precision@10', 'Precision@20',
        'Recall@10', 'Recall@20',
        'SMR@10', 'SMR@20',
        'overall_exposure_fairness@10', 'overall_exposure_fairness@20'
    ]
    
    table_data = []
    baseline_results = results_dict.get(baseline_name, {})
    
    for variant_name in ABLATION_CONFIGS.keys():
        row = {'Model Variant': variant_name}
        variant_results = results_dict.get(variant_name, {})
        
        for metric in metric_order:
            value = variant_results.get(metric, 0.0)
            row[metric] = f"{value:.5f}"
            
            if baseline_name in results_dict and metric in baseline_results:
                baseline_value = baseline_results[metric]
                if abs(baseline_value) > 1e-8:
                    change_pct = ((value - baseline_value) / abs(baseline_value)) * 100
                    row[f"{metric}_change"] = f"{change_pct:+.2f}%"
                else:
                    row[f"{metric}_change"] = "N/A"
            else:
                row[f"{metric}_change"] = "N/A"
        
        table_data.append(row)
    
    df = pd.DataFrame(table_data)
    return df


def save_results(results_dict, output_dir):

    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, 'ablation_results.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)

    df = format_results_table(results_dict)

    csv_path = os.path.join(output_dir, 'ablation_results.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    

    print(f"\n{'='*80}")
    print(f"Results saved: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="ablation experiment")

    parser.add_argument('--hf_script_path', type=str, default='./hg_struc.py')
    parser.add_argument('--datascript_path', type=str, default='./datascript.py')
    parser.add_argument('--embedding_dir', type=str, default='./dataset-dorec/bert_embedding')
    parser.add_argument('--hyperedge_dir', type=str, default='./dataset-dorec/hyperedges')
    parser.add_argument('--hf_data_dir', type=str, default='./dataset-dorec')
    parser.add_argument('--data_split_dir', type=str, default='./dataset-dorec/splits')
    parser.add_argument('--log_dir', type=str, default='./logs')
    parser.add_argument('--model_dir', type=str, default='./models')
    parser.add_argument('--ablation_output_dir', type=str, default='./new_ablation_results')

    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train_ratio', type=float, default=0.7)
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--test_ratio', type=float, default=0.15)
    parser.add_argument('--top_k_doctor', type=float, default=0.1)
    
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--wd', type=float, default=1e-5)
    parser.add_argument('--embed_dim', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--temp', type=float, default=0.5)
    parser.add_argument('--display_step', type=int, default=5)
    parser.add_argument('--stopping_steps', type=int, default=5)
    parser.add_argument('--top_k', type=int, default=10)
    parser.add_argument('--eval_ks', type=int, nargs='+', default=[10, 20])
    
    parser.add_argument('--lambda_inter', type=float, default=1e-3)
    parser.add_argument('--lambda_prof', type=float, default=1e-3)
    parser.add_argument('--lambda_rec', type=float, default=1e-3)
    parser.add_argument('--gamma', type=float, default=1.0)
    parser.add_argument('--delta', type=float, default=0.1)
    parser.add_argument('--tau', type=float, default=0.1)

    parser.add_argument('--ablation', type=str, default='all',
                       choices=['all'] + list(ABLATION_CONFIGS.keys()))
    parser.add_argument('--skip_preprocess', action='store_true')
    
    args = parser.parse_args()

    if not (abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) < 1e-5):
        raise ValueError("Train + val + test ratio must equal 1.0")

    for dir_path in [args.hf_data_dir, args.data_split_dir, args.log_dir, args.model_dir, args.ablation_output_dir]:
        os.makedirs(dir_path, exist_ok=True)

    if not args.skip_preprocess:
        print("=== Data preprocess ===")
        from main import preprocess_hf_struc, preprocess_datascript
        preprocess_hf_struc(args)
        preprocess_datascript(args)

    if args.ablation == 'all':
        ablation_names = list(ABLATION_CONFIGS.keys())
    else:
        ablation_names = [args.ablation]

    all_results = {}
    
    for ablation_name in ablation_names:

        original_log_dir = args.log_dir
        original_model_dir = args.model_dir
        args.log_dir = os.path.join(args.ablation_output_dir, f"logs_{ablation_name.replace(' ', '_').replace('/', '_')}")
        args.model_dir = os.path.join(args.ablation_output_dir, f"models_{ablation_name.replace(' ', '_').replace('/', '_')}")
        os.makedirs(args.log_dir, exist_ok=True)
        os.makedirs(args.model_dir, exist_ok=True)
        
        try:
            metrics = run_ablation_experiment(args, ablation_name)
            all_results[ablation_name] = metrics
        except Exception as e:
            print(f"waring: {ablation_name}: {e}")
            import traceback
            traceback.print_exc()
            all_results[ablation_name] = {}

        args.log_dir = original_log_dir
        args.model_dir = original_model_dir

    save_results(all_results, args.ablation_output_dir)
    
    print("\n=== All experiments done ===")


if __name__ == "__main__":
    main()

