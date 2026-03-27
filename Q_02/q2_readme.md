# Disentangled Representation Learning for Speaker Recognition

Implementation of the paper "Disentangled Representation Learning for Environment-agnostic Speaker Recognition"

## Directory Structure
```
.
├── configs/
│   └── config.yaml  # Configuration file
├── train_and_loss.ipynb    # Training and Evaluation notebook
├── q2_readme.md
├── results/    # Main results
│   └── results.csv
│   └── train_loss.png
│   └── validation_accuracy.png
    └── eer_comparision.png
├── requirements.txt
└── review.pdf
```

## Setup
Make sure uv package manager is installed
Then run these commands in order
```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Run
Run the **train_and_eval.ipynb** notebook by selecting the above created virtual environment as kernel.
This notebook contains detailed implementation of Disentangled Representation Learning(DRL) model , a baseline model and 
a improvement over DRL model

## Results
| Model | Accuracy | EER |
|-------|----------|---------|
| Baseline | 0.5635 | 0.0086|
| DRL | 0.5485 | 0.0010|
| DRL(Improved)| 0.5250 | 0.1098 |




## Plots and Tables Generated
results
    └── results.csv
    └── train_loss.png
    └── validation_accuracy.png
    └── eer_comparision.png
- `results/train_loss.png` - Training losses visualization
- `results/validation_accuracy.png` - Validation accuracy visualization
- `results/eer_comparision.png` - EER comparision plots
- `results/results.csv` - contains accuracy, EER of all models trained