"""Core training loops for Federated Learning (FedAvg), Local Learning, and Centralized Learning."""

from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data import make_dataloader
from src.model import DiabetesMLP, compute_pos_weight, evaluate_model


def train_epochs(
    model: nn.Module,
    X_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
    batch_size: int,
    epochs: int,
    lr: float,
    pos_weight: torch.Tensor,
    device: torch.device,
) -> nn.Module:
    """Train a PyTorch model for a specified number of epochs on device-resident tensors."""
    model.to(device)
    model.train()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_samples = X_tensor.shape[0]

    for _ in range(epochs):
        perm = torch.randperm(n_samples, device=device)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            x_batch = X_tensor[idx]
            y_batch = y_tensor[idx]
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

    return model


def fedavg_aggregate(
    client_state_dicts: List[OrderedDict],
    client_sizes: List[int],
) -> OrderedDict:
    """Aggregate client model parameters using sample-size-weighted Federated Averaging (FedAvg).

    w^{t+1} = sum_{k=1}^{K} (n_k / N) * w_k^{t+1}
    """
    total_samples = float(sum(client_sizes))
    if total_samples <= 0:
        raise ValueError("Total client sample count must be positive.")

    aggregated = OrderedDict()
    for key in client_state_dicts[0].keys():
        weighted_sum = None
        for state_dict, n_k in zip(client_state_dicts, client_sizes):
            weight = n_k / total_samples
            term = state_dict[key].float() * weight
            weighted_sum = term if weighted_sum is None else weighted_sum + term
        aggregated[key] = weighted_sum.type_as(client_state_dicts[0][key])

    return aggregated


def run_federated_learning(
    clients_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    test_loader: DataLoader,
    input_dim: int,
    num_rounds: int,
    local_epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
) -> Tuple[DiabetesMLP, List[Dict[str, float]], Dict[str, float], np.ndarray, np.ndarray]:
    """Run synchronous Cross-Silo Horizontal Federated Learning with FedAvg."""
    torch.manual_seed(seed)
    global_model = DiabetesMLP(input_dim=input_dim).to(device)

    client_tensors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    client_pos_weights: Dict[str, torch.Tensor] = {}
    client_sizes: Dict[str, int] = {}

    for name, (X_c, y_c) in clients_data.items():
        client_tensors[name] = (
            torch.tensor(X_c, dtype=torch.float32, device=device),
            torch.tensor(y_c, dtype=torch.float32, device=device).unsqueeze(1),
        )
        client_pos_weights[name] = compute_pos_weight(y_c, device)
        client_sizes[name] = len(y_c)

    history: List[Dict[str, float]] = []

    print(f"\n[Federated Learning - FedAvg] Running {num_rounds} communication rounds ({local_epochs} local epoch(s)/round)...", flush=True)
    for rnd in range(1, num_rounds + 1):
        local_states: List[OrderedDict] = []
        sizes: List[int] = []

        global_weights = copy.deepcopy(global_model.state_dict())

        for name in clients_data.keys():
            local_model = DiabetesMLP(input_dim=input_dim).to(device)
            local_model.load_state_dict(global_weights)
            X_t, y_t = client_tensors[name]
            train_epochs(
                model=local_model,
                X_tensor=X_t,
                y_tensor=y_t,
                batch_size=batch_size,
                epochs=local_epochs,
                lr=lr,
                pos_weight=client_pos_weights[name],
                device=device,
            )
            local_states.append(copy.deepcopy(local_model.state_dict()))
            sizes.append(client_sizes[name])

        # Server-side FedAvg aggregation
        new_global_weights = fedavg_aggregate(local_states, sizes)
        global_model.load_state_dict(new_global_weights)

        metrics, _, _ = evaluate_model(global_model, test_loader, device)
        round_record = {"round": rnd, **metrics}
        history.append(round_record)

        if rnd == 1 or rnd % max(1, num_rounds // 5) == 0 or rnd == num_rounds:
            print(
                f"  Round {rnd:02d}/{num_rounds} | "
                f"Acc: {metrics['accuracy']:.4f} | Prec: {metrics['precision']:.4f} | "
                f"Rec: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f} | AUC: {metrics['roc_auc']:.4f}"
            )

    final_metrics, y_true, y_prob = evaluate_model(global_model, test_loader, device)
    return global_model, history, final_metrics, y_true, y_prob


def run_local_learning(
    clients_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    test_loader: DataLoader,
    input_dim: int,
    total_epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float], Dict[str, np.ndarray]]:
    """Train an independent local model on each hospital silo without collaboration."""
    per_client_metrics: Dict[str, Dict[str, float]] = {}
    per_client_probs: Dict[str, np.ndarray] = {}

    print(f"\n[Local Learning] Training {len(clients_data)} isolated hospital models ({total_epochs} epochs each)...", flush=True)
    for idx, (name, (X_c, y_c)) in enumerate(clients_data.items()):
        torch.manual_seed(seed + idx)
        model = DiabetesMLP(input_dim=input_dim).to(device)
        X_t = torch.tensor(X_c, dtype=torch.float32, device=device)
        y_t = torch.tensor(y_c, dtype=torch.float32, device=device).unsqueeze(1)
        pos_weight = compute_pos_weight(y_c, device)

        train_epochs(
            model=model,
            X_tensor=X_t,
            y_tensor=y_t,
            batch_size=batch_size,
            epochs=total_epochs,
            lr=lr,
            pos_weight=pos_weight,
            device=device,
        )

        metrics, _, y_prob = evaluate_model(model, test_loader, device)
        per_client_metrics[name] = metrics
        per_client_probs[name] = y_prob

        print(
            f"  {name:<26s} (n={len(y_c):6d}) | "
            f"Acc: {metrics['accuracy']:.4f} | Prec: {metrics['precision']:.4f} | "
            f"Rec: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f} | AUC: {metrics['roc_auc']:.4f}"
        )

    avg_metrics = {
        key: float(np.mean([m[key] for m in per_client_metrics.values()]))
        for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]
    }
    return per_client_metrics, avg_metrics, per_client_probs


def run_centralized_learning(
    X_train: np.ndarray,
    y_train: np.ndarray,
    test_loader: DataLoader,
    input_dim: int,
    total_epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
) -> Tuple[DiabetesMLP, Dict[str, float], np.ndarray, np.ndarray]:
    """Train a centralized upper-bound benchmark model on the pooled dataset."""
    torch.manual_seed(seed)
    model = DiabetesMLP(input_dim=input_dim).to(device)
    X_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_train, dtype=torch.float32, device=device).unsqueeze(1)
    pos_weight = compute_pos_weight(y_train, device)

    print(f"\n[Centralized Learning] Training upper-bound benchmark on pooled data ({total_epochs} epochs)...", flush=True)
    train_epochs(
        model=model,
        X_tensor=X_t,
        y_tensor=y_t,
        batch_size=batch_size,
        epochs=total_epochs,
        lr=lr,
        pos_weight=pos_weight,
        device=device,
    )

    metrics, y_true, y_prob = evaluate_model(model, test_loader, device)
    print(
        f"  Centralized (n={len(y_train):6d})          | "
        f"Acc: {metrics['accuracy']:.4f} | Prec: {metrics['precision']:.4f} | "
        f"Rec: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f} | AUC: {metrics['roc_auc']:.4f}"
    )
    return model, metrics, y_true, y_prob
