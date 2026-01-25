# HC2R Model Inference

## Running the Model

```bash
python load_saved_model.py --ablation "Full"
```
The download link of the sample dataset is available at [](https://pan.quark.cn/s/cd19d901392a (access code：MSQw)). Upon completion of the download, place the dataset files in the ./dataset-dorec directory.

## Output

Results are saved to:
- `new_ablation_results/logs_Full/inference_results.txt` - Evaluation metrics
- `new_ablation_results/logs_Full/inference_recs.json` - Recommendation results

## Requirements

- Python 3.8+
- PyTorch
- torch-geometric


