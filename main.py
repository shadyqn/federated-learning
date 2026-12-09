"""Main entry point for the Cross-Silo Horizontal Federated Learning experiment.

Compares Federated Learning (FedAvg), Local Learning, and Centralized Learning
on the public CDC Diabetes Health Indicators dataset across 5 simulated hospitals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import (
    HOSPITAL_NAMES,
    load_and_preprocess_data,
    make_dataloader,
    partition_hospital_clients,
)
from src.federated import (
    run_centralized_learning,
    run_federated_learning,
    run_local_learning,
)
from src.plots import (
    plot_fl_convergence,
    plot_paradigm_comparison,
    plot_roc_curves,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Federated Learning (FedAvg) vs Local vs Centralized on CDC Diabetes Health Indicators"
    )
    parser.add_argument("--rounds", type=int, default=20, help="Number of FL communication rounds (default: 20)")
    parser.add_argument("--local-epochs", type=int, default=1, help="Local training epochs per round (default: 1)")
    parser.add_argument("--batch-size", type=int, default=512, help="Mini-batch size (default: 512)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for Adam optimizer (default: 0.001)")
    parser.add_argument(
        "--split",
        type=str,
        choices=["non_iid", "iid"],
        default="non_iid",
        help="Client data split mode: 'non_iid' (realistic unequal hospitals) or 'iid' (default: non_iid)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory to cache dataset")
    parser.add_argument("--results-dir", type=str, default="results", help="Directory to save metrics and plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Cross-Silo Horizontal Federated Learning: Collaborative Diabetes Risk Prediction")
    print("=" * 78)
    print(f"Device: {device} | Split: {args.split} | Rounds: {args.rounds} | Local Epochs: {args.local_epochs}")

    # 1. Load & preprocess public CDC Diabetes Health Indicators dataset
    X_train, y_train, X_test, y_test, feature_names = load_and_preprocess_data(
        data_dir=args.data_dir, test_size=0.2, seed=args.seed
    )
    input_dim = X_train.shape[1]
    print(f"\nDataset loaded: {len(X_train) + len(X_test):,} total records | {input_dim} features")
    print(f"Train split: {len(X_train):,} ({y_train.mean() * 100:.2f}% positive) | "
          f"Test split: {len(X_test):,} ({y_test.mean() * 100:.2f}% positive)")

    # 2. Split training data among 5 simulated regional hospitals
    clients_data = partition_hospital_clients(
        X_train=X_train,
        y_train=y_train,
        hospital_names=HOSPITAL_NAMES,
        split_mode=args.split,
        seed=args.seed,
    )
    print(f"\nSimulated Hospital Partitions ({args.split.upper()}):")
    for name, (X_c, y_c) in clients_data.items():
        print(f"  - {name:<26s}: {len(y_c):6d} patients ({y_c.mean() * 100:5.2f}% diabetes positive)")

    test_loader = make_dataloader(X_test, y_test, batch_size=512, shuffle=False)
    total_equiv_epochs = args.rounds * args.local_epochs

    # 3 & 4 & 5. Run Federated Learning (FedAvg) across multiple communication rounds
    _, fl_history, fl_metrics, y_true, fl_probs = run_federated_learning(
        clients_data=clients_data,
        test_loader=test_loader,
        input_dim=input_dim,
        num_rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        seed=args.seed,
    )

    # 6 & 7. Run Local Learning (isolated hospitals) and Centralized Learning (pooled data)
    local_per_client, local_avg_metrics, local_probs = run_local_learning(
        clients_data=clients_data,
        test_loader=test_loader,
        input_dim=input_dim,
        total_epochs=total_equiv_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        seed=args.seed,
    )

    _, centralized_metrics, _, centralized_probs = run_centralized_learning(
        X_train=X_train,
        y_train=y_train,
        test_loader=test_loader,
        input_dim=input_dim,
        total_epochs=total_equiv_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        seed=args.seed,
    )

    # Build comparison table
    rows = [
        {"Paradigm": "Centralized Learning", **centralized_metrics},
        {"Paradigm": "Federated Learning (FedAvg)", **fl_metrics},
        {"Paradigm": "Local Learning (5-Hospital Avg)", **local_avg_metrics},
    ]
    for name, metrics in local_per_client.items():
        rows.append({"Paradigm": f"Local - {name}", **metrics})

    comparison_df = pd.DataFrame(rows)
    history_df = pd.DataFrame(fl_history)

    comparison_csv = results_dir / "comparison_metrics.csv"
    history_csv = results_dir / "fl_round_history.csv"
    summary_json = results_dir / "summary.json"

    comparison_df.to_csv(comparison_csv, index=False)
    history_df.to_csv(history_csv, index=False)

    summary_payload = {
        "config": vars(args),
        "dataset": {
            "name": "CDC Diabetes Health Indicators (UCI ID 891)",
            "num_features": input_dim,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
        },
        "centralized": centralized_metrics,
        "federated_fedavg": fl_metrics,
        "local_average": local_avg_metrics,
        "local_per_hospital": local_per_client,
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Generate plots
    plot_fl_convergence(fl_history, results_dir / "fl_convergence.png")
    plot_paradigm_comparison(
        centralized_metrics, fl_metrics, local_avg_metrics, results_dir / "paradigm_comparison.png"
    )
    plot_roc_curves(y_true, centralized_probs, fl_probs, local_probs, results_dir / "roc_curves.png")

    print("\n" + "=" * 78)
    print("FINAL BENCHMARK COMPARISON (Held-Out Global Test Set)")
    print("=" * 78)
    print(comparison_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nSaved results to:", results_dir.resolve())


if __name__ == "__main__":
    main()
