

import os
import sys
import argparse
import torch
import json
import pickle

sys.path.append(os.path.dirname(__file__))

from ablation_experiment import (
    FixedAblationRecommendationModel,
    FixedAblationJointLoss,
    FixedAblationTrainer,
    ABLATION_CONFIGS
)
from utils.train import (
    load_global_data, build_dataloader, build_val_batch, build_test_batch,
    get_val_test_data
)


def load_model_for_inference(args, ablation_name, model_path):

    config = ABLATION_CONFIGS[ablation_name]

    global_data = load_global_data(args)

    device = torch.device(args.device)
    if hasattr(global_data, 'features'):
        global_data['features'] = global_data['features'].to(device)
    if 'hyperedge_index_sub' in global_data:
        global_data['hyperedge_index_sub'] = global_data['hyperedge_index_sub'].to(device)
    if 'node_types' in global_data:
        global_data['node_types'] = global_data['node_types'].to(device)
    if 'treatment_counts' in global_data:
        global_data['treatment_counts'] = global_data['treatment_counts'].to(device)
    if 'doctor_exposure' in global_data:
        global_data['doctor_exposure'] = global_data['doctor_exposure'].to(device)
    if 'mu_e' in global_data:
        global_data['mu_e'] = global_data['mu_e'].to(device)
    if 'hyperedge_indices_obj' in global_data:
        for key in global_data['hyperedge_indices_obj']:
            global_data['hyperedge_indices_obj'][key] = global_data['hyperedge_indices_obj'][key].to(device)


    test_batch = build_test_batch(global_data, args)
    test_data = get_val_test_data(global_data, 'test')
    dr_info = global_data['dr_info']


    device = torch.device(args.device)


    model = FixedAblationRecommendationModel(
        in_dim=args.embed_dim,
        hidden_dim=args.embed_dim,
        num_layers=args.num_layers,
        tau=args.temp,
        enable_interview=config.get('enable_interview', True),
        enable_profview=config.get('enable_profview'),
        enable_edge_attention=config.get('enable_edge_attention'),
        enable_symptom_attention=config.get('enable_symptom_attention')
    )


    print(f"Loading model from: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    return model, test_batch, test_data, dr_info, config


def run_inference(args, ablation_name):


    ablation_dir_name = ablation_name.replace(' ', '_').replace('/', '_')
    model_dir = os.path.join(args.ablation_output_dir, f"models_{ablation_dir_name}")
    log_dir = os.path.join(args.ablation_output_dir, f"logs_{ablation_dir_name}")
    model_path = os.path.join(model_dir, "best_model.pt")

    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return None

    print(f"\n{'='*80}")
    print(f"Running inference for: {ablation_name}")
    print(f"{'='*80}")


    model, test_batch, test_data, dr_info, config = load_model_for_inference(
        args, ablation_name, model_path
    )


    device = torch.device(args.device)
    if isinstance(test_batch, dict):
        test_batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                      for k, v in test_batch.items()}


    print("\nRunning inference on test set...")
    with torch.no_grad():
        embeddings, _, _, _, _, _, _ = model(test_batch)
        z_fusion = embeddings['Z_fusion']


        test_recs = model.generate_recommendations(
            data={
                'patient_ids': test_data['patient_ids'],
                'doctor_ids': test_data['doctor_ids'],
                'z_fusion': z_fusion,
                'interacted_pairs': test_data['test_interactions']
            },
            top_k=max(args.eval_ks)
        )


    from metrics.evaluate import Evaluator
    evaluator = Evaluator()

    print("\nEvaluating results...")
    metrics = evaluator.evaluate(
        origin=test_data['test_interactions'],
        res=test_recs,
        N=args.eval_ks,
        q_illness=test_data['q_illness'],
        dr_info=dr_info,
        progress_bar=True
    )


    os.makedirs(log_dir, exist_ok=True)


    recs_save_path = os.path.join(log_dir, "inference_recs.json")
    test_recs_serializable = {
        str(p): [(int(d), float(s)) for d, s in recs]
        for p, recs in test_recs.items()
    }
    with open(recs_save_path, "w", encoding="utf-8") as f:
        json.dump(test_recs_serializable, f, indent=2, ensure_ascii=False)
    print(f"Recommendations saved to {recs_save_path}")


    result_path = os.path.join(log_dir, "inference_results.txt")
    with open(result_path, "w") as f:
        f.write(f"Inference Results (Loaded from: {model_path})\n")
        f.write(f"Model Config: {config.get('name', ablation_name)}\n")
        f.write("-" * 50 + "\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v:.5f}\n")
            print(f"{k}: {v:.5f}")
    print(f"Results saved to {result_path}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Load and run inference with saved ablation model")

    parser.add_argument('--hf_data_dir', type=str, default='./dataset-dorec')
    parser.add_argument('--data_split_dir', type=str, default='./dataset-dorec/splits')
    parser.add_argument('--ablation_output_dir', type=str, default='./new_ablation_results')

    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--eval_ks', type=int, nargs='+', default=[10, 20])

    parser.add_argument('--embed_dim', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--temp', type=float, default=0.5)
    parser.add_argument('--batch_size', type=int, default=256)

    parser.add_argument('--ablation', type=str, default='Full',
                       choices=list(ABLATION_CONFIGS.keys()))

    args = parser.parse_args()


    for dir_path in [args.hf_data_dir, args.data_split_dir, args.ablation_output_dir]:
        os.makedirs(dir_path, exist_ok=True)


    metrics = run_inference(args, args.ablation)

    if metrics:
        print("\n" + "="*80)
        print("Inference completed successfully!")
        print("="*80)


if __name__ == "__main__":
    main()

