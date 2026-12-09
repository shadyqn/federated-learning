# Federated Learning for Diabetes Risk Prediction

This project simulates Cross-Silo Horizontal Federated Learning using Federated Averaging (FedAvg) on the public CDC Diabetes Health Indicators dataset (UCI ML Repository ID 891). It compares Federated Learning, Local Learning, and Centralized Learning across 5 simulated hospitals.

## Project Files

- `main.py`: Runs the full experiment (downloads the dataset, splits it across 5 hospitals, trains all three setups, and saves tables and plots).
- `src/data.py`: Downloads and caches `data/cdc_diabetes.csv`, scales the 21 features, and splits the training data across 5 simulated hospitals (`non_iid` or `iid`).
- `src/model.py`: Defines the PyTorch MLP binary classifier and computes Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
- `src/federated.py`: Implements FedAvg aggregation along with the Federated, Local, and Centralized training loops.
- `src/plots.py`: Saves convergence, comparison, and ROC curve plots into `results/`.
- `ProjectProposal.docx`: Written project proposal describing the healthcare scenario, architecture, workflow, benefits, and challenges.

## How to Run

```powershell
python main.py
```

You can also adjust the settings from the command line:

```powershell
python main.py --rounds 25 --local-epochs 1 --split non_iid
python main.py --rounds 25 --local-epochs 1 --split iid
```

## Outputs (`results/`)

- `comparison_metrics.csv`: Final test metrics for Centralized, Federated (FedAvg), Local Average, and each individual hospital.
- `fl_round_history.csv`: Global Federated Learning metrics after each communication round.
- `summary.json`: Saved run configuration and metrics.
- `fl_convergence.png`, `paradigm_comparison.png`, `roc_curves.png`: Result charts.
