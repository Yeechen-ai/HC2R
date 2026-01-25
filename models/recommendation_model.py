import torch
import torch.nn as nn
import torch.nn.functional as F
from models.interview import InteractiveView  
from models.profview import ProfessionView    

class RecommendationModel(nn.Module):

    def __init__(self, in_dim, hidden_dim, num_layers=2, tau=0.5):
        super(RecommendationModel, self).__init__()
        
        self.interactive_view = InteractiveView(in_dim, hidden_dim, num_layers, tau)
        self.professional_view = ProfessionView (in_dim, hidden_dim, num_layers)
        
        self.fusion_gate = nn.Linear(hidden_dim * 2, hidden_dim)  
        self.fusion_mlp = nn.Sequential(                          
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.score_head = nn.Linear(1, 1)  



    def forward(self, batch):

        
        interactive_data = type('Data', (object,), {
            'x': batch['x_sub'],  
            'hyperedge_index': batch['hyperedge_index_sub'],  
            'node_types': batch['node_types_sub'],  
            'patient_mask': batch['patient_mask_sub']  
        })
        
        professional_data = type('Data', (object,), {
            'x': batch['x_obj'],  
            'hyperedge_indices': batch['hyperedge_indices_obj'],  
            'Number of medical treatments': batch.get('treatment_counts', None)
        })

        z_inter = self.interactive_view(interactive_data)  
        z_prof = self.professional_view(professional_data)    
        z_fusion = self._fuse_views(z_inter, z_prof)      

        doctor_ids = batch['doctor_ids']  
        z_prof_doctors = z_prof[doctor_ids]  
        sim_matrix = F.cosine_similarity(z_prof_doctors.unsqueeze(1), z_prof_doctors.unsqueeze(0), dim=-1)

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

        return embeddings, triplets, doctor_sets, sim_matrix, exposure, mu_e


    def _fuse_views(self, z_inter, z_prof):

        
        gate = torch.sigmoid(self.fusion_gate(torch.cat([z_inter, z_prof], dim=1)))  
        z_gated = gate * z_inter + (1 - gate) * z_prof  
        
        z_mlp = self.fusion_mlp(torch.cat([z_inter, z_prof], dim=1))  
        
        return z_gated + z_mlp

    def generate_recommendations(self, data, top_k):

        
        patient_ids = data['patient_ids']  
        doctor_ids = data['doctor_ids']  

        
        patient_ids = [int(p) for p in patient_ids]
        doctor_ids = [int(d) for d in doctor_ids]


        z_fusion = data['z_fusion']  
        
        interacted_pairs = data.get('interacted_pairs', set())
        if not isinstance(interacted_pairs, set):
            if isinstance(interacted_pairs, dict):
                interacted_pairs = {(p,d) for p, doctor_dict in interacted_pairs.items()
                                    for d in doctor_dict.keys()}
            else:
                interacted_pairs = set(interacted_pairs)
                

        
        if len(patient_ids) != z_fusion[patient_ids].shape[0]:
            raise ValueError(f"mismatch：{len(patient_ids)} vs {z_fusion[patient_ids].shape[0]}")
        if len(doctor_ids) != z_fusion[doctor_ids].shape[0]:
            raise ValueError(f"mismatch：{len(doctor_ids)} vs {z_fusion[doctor_ids].shape[0]}")

        
        patient_emb = z_fusion[patient_ids]  
        doctor_emb = z_fusion[doctor_ids]    
        
        scores = torch.matmul(patient_emb, doctor_emb.t())  

        
        recs = {}
        for idx, p in enumerate(patient_ids):
            
            doctor_score_pairs = list(zip(doctor_ids, scores[idx].tolist()))
            
            filtered_pairs = [
                (d, s) for d, s in doctor_score_pairs
                
            ]
            
            sorted_pairs = sorted(filtered_pairs, key=lambda x: x[1], reverse=True)[:top_k]
            recs[p] = sorted_pairs

        return recs

