import torch
import torch.optim as optim
import time
import os
import copy
import pickle
import numpy as np
from tqdm import tqdm
from collections import defaultdict, Counter
from sklearn.preprocessing import StandardScaler
from metrics.evaluate import Evaluator
from models.recommendation_model import RecommendationModel
from loss.fair_loss import JointLoss



def load_global_data(args):
    
    global_data = {}
    
    hf_data_dir = args.hf_data_dir  
    with open(os.path.join(hf_data_dir, 'features.pickle'), 'rb') as f:
        global_data['features'] = torch.tensor(pickle.load(f), dtype=torch.float32)  
    with open(os.path.join(hf_data_dir, 'hypergraph1.pickle'), 'rb') as f:
        global_data['hypergraph1'] = pickle.load(f)  
    with open(os.path.join(hf_data_dir, 'hypergraph2.pickle'), 'rb') as f:
        global_data['hypergraph2'] = pickle.load(f)  
    with open(os.path.join(hf_data_dir, 'node_type.pickle'), 'rb') as f:
        global_data['node_types'] = torch.tensor(pickle.load(f), dtype=torch.int32)  

    
    split_data_dir = args.data_split_dir
    with open(os.path.join(split_data_dir, 'split_dataset.pickle'), 'rb') as f:
        global_data['split_dataset'] = pickle.load(f)  
    with open(os.path.join(split_data_dir, 'doctor_strength_sets.pickle'), 'rb') as f:
        global_data['doctor_sets'] = pickle.load(f)  
    with open(os.path.join(split_data_dir, 'contrastive_learning_data.pickle'), 'rb') as f:
        global_data['contrastive_data'] = pickle.load(f)  
    with open(os.path.join(split_data_dir, 'q_illness.pickle'), 'rb') as f:
        global_data['q_illness'] = pickle.load(f)  
    with open(os.path.join(split_data_dir, 'dr_info.pickle'), 'rb') as f:
        global_data['dr_info'] = pickle.load(f)  
    with open(os.path.join(split_data_dir, 'treatment_counts.pickle'), 'rb') as f:  
        global_data['treatment_counts'] = torch.tensor(pickle.load(f), dtype=torch.float32)

    
    NODE_TYPES = {'patient': 0, 'doctor': 1, 'symptom': 2, 'illness': 3, 'context': 4}
    global_data['patient_ids'] = torch.where(global_data['node_types'] == NODE_TYPES['patient'])[0]
    global_data['doctor_ids'] = torch.where(global_data['node_types'] == NODE_TYPES['doctor'])[0]
    global_data['symptom_ids'] = torch.where(global_data['node_types'] == NODE_TYPES['symptom'])[0]
    global_data['illness_ids'] = torch.where(global_data['node_types'] == NODE_TYPES['illness'])[0]

    
    
    
    e1_he_ids = list(global_data['hypergraph1'].keys())
    e1_id_map = {he_id: idx for idx, he_id in enumerate(e1_he_ids)}  
    global_data['num_hyperedges_e1'] = len(e1_id_map)  

    he1_connections = []
    for he_id, nodes in global_data['hypergraph1'].items():
        mapped_he_id = e1_id_map[he_id]  
        for node in nodes:
            he1_connections.append((node, mapped_he_id))  
    global_data['hyperedge_index_sub'] = torch.tensor(he1_connections, dtype=torch.int64).T  

    
    hyperedge_indices_obj = {}
    
    for e_type in ['E2', 'E3', 'E4']:
        
        e_he_ids = [he_id for he_id in global_data['hypergraph2'].keys() if he_id.startswith(e_type)]
        e_id_map = {he_id: idx for idx, he_id in enumerate(e_he_ids)}  
        global_data[f'num_hyperedges_{e_type}'] = len(e_id_map)  

        e_connections = []
        for he_id, nodes in global_data['hypergraph2'].items():
            if he_id.startswith(e_type):
                mapped_he_id = e_id_map[he_id]  
                for node in nodes:
                    e_connections.append((node, mapped_he_id))
        hyperedge_indices_obj[e_type] = torch.tensor(e_connections, dtype=torch.int64).T
    global_data['hyperedge_indices_obj'] = hyperedge_indices_obj

    
    e3_connections = hyperedge_indices_obj['E3']
    num_e3_connections = e3_connections.shape[1] if e3_connections.numel() > 0 else 0
    if len(global_data['treatment_counts']) != num_e3_connections:
        
        global_data['treatment_counts'] = torch.nn.functional.pad(
            global_data['treatment_counts'],
            (0, max(0, num_e3_connections - len(global_data['treatment_counts']))),
            mode='constant',
            value=0
        )[:num_e3_connections]

    
    doctor_illness_map = defaultdict(set)
    e3_he_ids = [he_id for he_id in global_data['hypergraph2'].keys() if he_id.startswith('E3')]
    for he_id in e3_he_ids:
        nodes = global_data['hypergraph2'][he_id]
        doctors_in_he = [n for n in nodes if n in global_data['doctor_ids']]
        illnesses_in_he = [n for n in nodes if n in global_data['illness_ids']]
        for d in doctors_in_he:
            doctor_illness_map[d].update(illnesses_in_he)

    
    for dr_node_id in global_data['doctor_ids']:
        
        if dr_node_id in global_data['dr_info']:
            global_data['dr_info'][dr_node_id]['illness_ids'] = list(doctor_illness_map.get(dr_node_id, [-1]))
        else:
            global_data['dr_info'][dr_node_id] = {'illness_ids': [-1]}  

    
    doctor_exposure = torch.tensor(
        [global_data['doctor_sets']['exposure'].get(d, 0) for d in global_data['doctor_ids']],
        dtype=torch.float32
    )
    global_data['doctor_exposure'] = doctor_exposure
    global_data['mu_e'] = torch.mean(doctor_exposure)
    return global_data


def build_dataloader(mode, global_data, args):

    
    split_data = global_data['split_dataset'][mode]
    pos_pairs = split_data['positive']  
    neg_pairs = split_data['negative']  

    
    
    patient_pos = defaultdict(list)
    for p, d in pos_pairs:
        patient_pos[p].append(d)  
    patient_neg = defaultdict(list)
    for p, d in neg_pairs:
        patient_neg[p].append(d)  

    
    triplets = []
    valid_patients = [p for p in patient_pos if
                      p in patient_neg and len(patient_pos[p]) > 0 and len(patient_neg[p]) > 0]
    for p in valid_patients:
        
        for d_pos in patient_pos[p]:
            
            required_neg = len(patient_pos[p]) * 5
            sampled_neg = patient_neg[p][:required_neg]  
            for d_neg in sampled_neg:
                triplets.append((p, d_pos, d_neg))

    
    pal_pairs = []
    he1 = global_data['hypergraph1']
    node_types = global_data['node_types']
    for he_id, nodes in he1.items():
        p_list = [n for n in nodes if node_types[n] == 0]  
        s_list = [n for n in nodes if node_types[n] == 2]  
        i_list = [n for n in nodes if node_types[n] == 3]  
        
        if len(p_list) > 0 and len(s_list) > 0 and len(i_list) > 0:
            for p in p_list:
                for s in s_list:
                    for i in i_list:
                        pal_pairs.append((p, s, i))

    
    bias_triplets = []
    bias_negatives = global_data['contrastive_data']['bias_negatives']
    for pi in valid_patients:  
        if pi in bias_negatives and len(bias_negatives[pi]) > 0:
            
            pk = bias_negatives[pi][0]
            bias_triplets.append((pi, pk))

    
    cvc_relations = global_data['contrastive_data']['relations']
    cvc_relations = {
        'r1': cvc_relations['patient_doctor'][:500]  
        ,'r2': cvc_relations['doctor_illness'][:500]
        ,'r3': cvc_relations['symptom_illness'][:500]
    }

    
    obj_relations = {}
    for r_name, pos_pairs_r in cvc_relations.items():
        neg_pairs_r = []
        if r_name == 'r1':  
            all_doctors = global_data['doctor_ids'].tolist()
            for p, d_pos in pos_pairs_r:
                d_neg = np.random.choice([d for d in all_doctors if d != d_pos])
                neg_pairs_r.append((p, d_neg))
        elif r_name == 'r2':  
            all_illnesses = global_data['illness_ids'].tolist()
            for d, i_pos in pos_pairs_r:
                i_neg = np.random.choice([i for i in all_illnesses if i != i_pos])
                neg_pairs_r.append((d, i_neg))
        elif r_name == 'r3':  
            all_illnesses = global_data['illness_ids'].tolist()
            for s, i_pos in pos_pairs_r:
                i_neg = np.random.choice([i for i in all_illnesses if i != i_pos])
                neg_pairs_r.append((s, i_neg))
        obj_relations[r_name] = (pos_pairs_r, neg_pairs_r)

    
    def batch_generator():
        batch_size = args.batch_size
        for i in range(0, len(triplets), batch_size):
            batch_triplets = triplets[i:i + batch_size]
            batch_patients = [p for p, d_pos, d_neg in batch_triplets]

            
            batch = {
                
                'x_sub': global_data['features'],
                'hyperedge_index_sub': global_data['hyperedge_index_sub'],
                'node_types_sub': global_data['node_types'],
                'patient_mask_sub': (global_data['node_types'] == 0).bool(),

                
                'x_obj': global_data['features'],
                'hyperedge_indices_obj': global_data['hyperedge_indices_obj'],
                'treatment_counts': global_data['treatment_counts'],

                
                'sub_triplets': batch_triplets,
                'obj_relations': obj_relations,
                'rec_triplets': batch_triplets,
                'pal_pairs': pal_pairs[:len(batch_triplets)],  
                'bias_triplets': bias_triplets[:len(batch_triplets)],
                'cvc_relations': cvc_relations,

                
                'doctor_ids': global_data['doctor_ids'],
                'strong_doctors': global_data['doctor_sets']['strong'],
                'weak_doctors': global_data['doctor_sets']['weak'],
                'doctor_exposure': global_data['doctor_exposure'],
                'mu_e': global_data['mu_e']
            }
            yield batch

    
    batches = list(batch_generator())
    if mode == 'train':
        np.random.shuffle(batches)
    return batches


def build_val_batch(global_data, args):
    
    val_batches = build_dataloader('val', global_data, args)
    return val_batches[0] if val_batches else None  


def build_test_batch(global_data, args):
    
    test_batches = build_dataloader('test', global_data, args)
    return test_batches[0] if test_batches else None  



class Trainer:
    def __init__(self, args, model, train_loader, val_batch, test_batch, val_data, test_data, dr_info):
        self.args = args
        self.device = args.device
        self.model = model.to(self.device)
        self.train_loader = train_loader  
        self.val_batch = self._move_to_device(val_batch) if val_batch else None
        self.test_batch = self._move_to_device(test_batch) if test_batch else None
        self.val_data = val_data
        self.test_data = test_data
        self.dr_info = dr_info

        
        self.optimizer = optim.Adam(self.model.parameters(), lr=args.lr, weight_decay=args.wd)
        self.loss_fn = JointLoss(args, self.model)
        self.evaluator = Evaluator()

        
        self.stopping_steps = args.stopping_steps
        self.best_val_recall = -1
        self.best_model = None
        self.counter = 0
        self.best_epoch = 0
        self.log_dir = args.log_dir
        self.model_dir = args.model_dir
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)
        self.logs = defaultdict(list)

    def _move_to_device(self, batch):
        
        if isinstance(batch, dict):
            
            return {key: self._move_to_device(value) for key, value in batch.items()}
        elif isinstance(batch, list) or isinstance(batch, tuple):
            
            return [self._move_to_device(item) for item in batch]
        elif isinstance(batch, torch.Tensor):
            
            return batch.to(self.args.device)
        else:
            
            return batch

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        loss_dict_epoch = defaultdict(float)
        for batch in tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{self.args.epochs}"):
            
            batch = self._move_to_device(batch)

            
            embeddings, triplets, doctor_sets, sim_matrix, exposure, mu_e, global_to_local = self.model(batch)
            total_loss_batch, loss_dict = self.loss_fn(
                embeddings=embeddings,
                triplets=triplets,
                doctor_sets=doctor_sets,
                sim_matrix=sim_matrix,
                exposure=exposure,
                mu_e=mu_e,
                global_to_local=global_to_local
            )

            
            self.optimizer.zero_grad()
            total_loss_batch.backward()

            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            

            self.optimizer.step()

            
            total_loss += total_loss_batch.item()
            for k, v in loss_dict.items():
                loss_dict_epoch[k] += v.item()

        
        avg_loss = total_loss / len(self.train_loader)
        for k in loss_dict_epoch:
            loss_dict_epoch[k] /= len(self.train_loader)
            self.logs[k].append(loss_dict_epoch[k])
        self.logs['train_loss'].append(avg_loss)
        return avg_loss

    def save_q_illness(self, q_illness, filename):
        save_path = os.path.join(self.args.log_dir, filename)
        with open(save_path, "w") as f:
            for p, ill in q_illness.items():
                f.write(f"{p}\t{ill}\n")
        print(f"q_illness saved to {save_path}")

    def validate(self):
        print(f"\nValidating Epoch {self.counter + 1}...")
        self.model.eval()
        with torch.no_grad():
            
            embeddings, _, _, _, _, _, _ = self.model(self.val_batch)
            z_fusion = embeddings['Z_fusion']

            
            val_recs = self.model.generate_recommendations(
                data={
                    'patient_ids': self.val_data['patient_ids'],
                    'doctor_ids': self.val_data['doctor_ids'],
                    'z_fusion': z_fusion,
                    'interacted_pairs': self.val_data['test_interactions']
                },
                top_k=self.args.top_k
            )

            
            metrics = self.evaluator.evaluate(
                origin=self.val_data['test_interactions'],
                res=val_recs,
                N=[self.args.top_k],
                q_illness=self.val_data['q_illness'],
                dr_info=self.dr_info,
                progress_bar=True
            )
            val_recall = metrics[f"Recall@{self.args.top_k}"]

            
            if val_recall > self.best_val_recall:
                self.best_val_recall = val_recall
                self.best_model = copy.deepcopy(self.model)
                torch.save(self.best_model.state_dict(), os.path.join(self.model_dir, "best_model.pt"))
                self.best_epoch = self.counter + 1
                self.counter = 0
                print(f"Best model updated (Recall@{self.args.top_k}: {val_recall:.5f})")
            else:
                self.counter += 1
                print(f"Early stopping counter: {self.counter}/{self.stopping_steps}")
        return val_recall

    def test(self):
        print("\nTesting Best Model...")
        self.best_model.eval()
        print("Example of actual interaction data in the test set:", list(self.test_data['test_interactions'].items())[:2])
        with torch.no_grad():
            
            embeddings, _, _, _, _, _, _= self.best_model(self.test_batch)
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
                f.write(f"Test Results (Best Epoch: {self.best_epoch})\n")
                for k, v in metrics.items():
                    f.write(f"{k}: {v:.5f}\n")
                    print(f"{k}: {v:.5f}")
            print(f"Results saved to {result_path}")

    def train(self):
        print("Start Training...")
        for epoch in range(self.args.epochs):
            
            train_loss = self.train_epoch(epoch)
            
            if (epoch + 1) % self.args.display_step == 0:
                val_recall = self.validate()
                print(
                    f"Epoch {epoch + 1} | Train Loss: {train_loss:.4f} | Val Recall@{self.args.top_k}: {val_recall:.5f}")
                
                if self.counter >= self.stopping_steps:
                    print(f"Early stopping at Epoch {epoch + 1}")
                    break
        
        self.test()
        print(f"Training Done! Best Epoch: {self.best_epoch} | Best Val Recall: {self.best_val_recall:.5f}")



def get_val_test_data(global_data, mode):
    
    split_data = global_data['split_dataset'][mode]
    pos_pairs = split_data['positive']
    
    patient_ids = list(set(p for p, d in pos_pairs))
    test_interactions = defaultdict(dict)
    for p, d in pos_pairs:
        test_interactions[p][d] = 1
    
    q_illness = {p: global_data['q_illness'][p] for p in patient_ids if p in global_data['q_illness']}

    
    patient_ids = [int(p) for p in patient_ids]
    doctor_ids = [int(d) for d in global_data['doctor_ids'].tolist()]
    q_illness = {int(p): int(ill) if ill != -1 else -1 for p, ill in q_illness.items()}
    test_interactions = {int(p): {int(d): 1 for d in doc_dict.keys()}
                         for p, doc_dict in test_interactions.items()}
    return {
        'patient_ids': patient_ids,
        'doctor_ids': doctor_ids,
        'test_interactions': test_interactions,
        'q_illness': q_illness
    }

    
    
    
    
    
    



def run_train(args):
    
    global_data = load_global_data(args)
    
    train_loader = build_dataloader('train', global_data, args)
    val_batch = build_val_batch(global_data, args)
    test_batch = build_test_batch(global_data, args)
    val_data = get_val_test_data(global_data, 'val')
    test_data = get_val_test_data(global_data, 'test')
    
    dr_info = global_data['dr_info']
    
    model = RecommendationModel(
        in_dim=args.embed_dim,
        hidden_dim=args.embed_dim,
        num_layers=args.num_layers,
        tau=args.temp
    )
    
    trainer = Trainer(args, model, train_loader, val_batch, test_batch, val_data, test_data, dr_info)
    trainer.train()