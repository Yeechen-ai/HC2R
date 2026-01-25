# HC2R Model Inference

## Running the Model

```bash
python load_saved_model.py --ablation "Full"
```

## Output

Results are saved to:
- `new_ablation_results/logs_Full/inference_results.txt` - Evaluation metrics
- `new_ablation_results/logs_Full/inference_recs.json` - Recommendation results

## Requirements

- Python 3.8+
- PyTorch
- torch-geometric


