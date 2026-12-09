"""Dataset loading, preprocessing, and multi-hospital client partitioning.

Uses the public CDC Diabetes Health Indicators dataset (BRFSS 2015) from the
UCI Machine Learning Repository (dataset ID 891).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

UCI_CDC_DIABETES_URL = "https://archive.ics.uci.edu/static/public/891/data.csv"

HOSPITAL_NAMES: List[str] = [
    "Metro General Hospital",
    "Valley Community Clinic",
    "Lakeside Medical Center",
    "Northside Health Network",
    "Summit Regional Hospital",
]


def download_cdc_diabetes(data_dir: str | Path = "data") -> Path:
    """Download and cache the CDC Diabetes Health Indicators CSV."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    csv_path = data_path / "cdc_diabetes.csv"

    if csv_path.exists() and csv_path.stat().st_size > 0:
        return csv_path

    print(f"Downloading CDC Diabetes Health Indicators dataset from UCI ML Repository...")
    response = requests.get(UCI_CDC_DIABETES_URL, timeout=60)
    response.raise_for_status()
    csv_path.write_bytes(response.content)
    print(f"Saved dataset to {csv_path} ({csv_path.stat().st_size / (1024 * 1024):.2f} MB)")
    return csv_path


def load_and_preprocess_data(
    data_dir: str | Path = "data",
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load CSV, drop ID column if present, split stratified train/test, and standardize."""
    csv_path = download_cdc_diabetes(data_dir)
    df = pd.read_csv(csv_path)

    # Drop optional ID column if present
    for col in list(df.columns):
        if col.lower() in {"id", "unnamed: 0"}:
            df = df.drop(columns=[col])

    # Identify binary diabetes target column
    target_col = None
    for candidate in ["Diabetes_binary", "diabetes_binary", "Diabetes_012"]:
        if candidate in df.columns:
            target_col = candidate
            break
    if target_col is None:
        raise ValueError(f"Could not locate target column in columns: {list(df.columns)}")

    y = (df[target_col].values > 0).astype(np.float32)
    feature_df = df.drop(columns=[target_col])
    feature_names = list(feature_df.columns)
    X = feature_df.values.astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    return X_train, y_train, X_test, y_test, feature_names


def partition_hospital_clients(
    X_train: np.ndarray,
    y_train: np.ndarray,
    hospital_names: List[str] | None = None,
    split_mode: str = "non_iid",
    seed: int = 42,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Split training data across simulated hospital clients.

    Parameters
    ----------
    split_mode : {'non_iid', 'iid'}
        - 'non_iid': Unequal hospital sizes and skewed diabetes prevalence across
          the 5 hospitals (realistic cross-silo healthcare heterogeneity).
        - 'iid': Balanced stratified random split across all 5 hospitals.
    """
    if hospital_names is None:
        hospital_names = HOSPITAL_NAMES
    num_clients = len(hospital_names)
    rng = np.random.default_rng(seed)

    pos_idx = np.where(y_train == 1.0)[0]
    neg_idx = np.where(y_train == 0.0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    clients: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    if split_mode == "iid":
        pos_splits = np.array_split(pos_idx, num_clients)
        neg_splits = np.array_split(neg_idx, num_clients)
        for name, p_s, n_s in zip(hospital_names, pos_splits, neg_splits):
            idx = np.concatenate([p_s, n_s])
            rng.shuffle(idx)
            clients[name] = (X_train[idx], y_train[idx])
        return clients

    if split_mode == "non_iid":
        # Realistic cross-silo heterogeneity:
        # Different hospital capacities + skewed positive/negative proportions
        # (e.g., Valley Community Clinic is smaller with different prevalence
        # than Metro General Hospital).
        pos_props = np.array([0.34, 0.05, 0.25, 0.14, 0.22], dtype=np.float64)
        neg_props = np.array([0.28, 0.08, 0.17, 0.30, 0.17], dtype=np.float64)
        if num_clients != 5:
            pos_props = rng.dirichlet(np.full(num_clients, 0.8))
            neg_props = rng.dirichlet(np.full(num_clients, 1.5))

        pos_counts = (pos_props / pos_props.sum() * len(pos_idx)).astype(int)
        neg_counts = (neg_props / neg_props.sum() * len(neg_idx)).astype(int)
        pos_counts[-1] = len(pos_idx) - pos_counts[:-1].sum()
        neg_counts[-1] = len(neg_idx) - neg_counts[:-1].sum()

        p_cursor = 0
        n_cursor = 0
        for name, pc, nc in zip(hospital_names, pos_counts, neg_counts):
            p_slice = pos_idx[p_cursor : p_cursor + pc]
            n_slice = neg_idx[n_cursor : n_cursor + nc]
            p_cursor += pc
            n_cursor += nc
            idx = np.concatenate([p_slice, n_slice])
            rng.shuffle(idx)
            clients[name] = (X_train[idx], y_train[idx])
        return clients

    raise ValueError(f"Unsupported split_mode '{split_mode}'. Expected 'non_iid' or 'iid'.")


def make_dataloader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 256,
    shuffle: bool = True,
) -> DataLoader:
    """Create a PyTorch DataLoader from numpy arrays."""
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32).unsqueeze(1),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
