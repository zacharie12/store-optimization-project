"""
forecasting.py — Demand forecasting with multiple model architectures.

Orders model uses Attention-LSTM (best R²) with XGBoost quantile fallback
for capacity projection intervals (p10/p50/p90).

Pickups model uses Facebook Prophet for daily predictions with hourly
disaggregation — Prophet captures weekly seasonality (Shabbat) naturally.

XGBoost quantile models provide prediction intervals for capacity worst-case
planning. The LSTM comparison is for model selection; XGBoost handles the
quantile output that the capacity engine needs.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, Tuple, Optional, List
from pathlib import Path
import pickle
import json
import logging

log = logging.getLogger(__name__)

ARTIFACTS_DIR = Path("output/model_artifacts")


def _compute_metrics(y_true, y_pred, label: str = "") -> Dict:
    return {
        "label": label,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


# ── Attention-LSTM / Attention-GRU ──────────────────────────

class TimeSeriesDataset(Dataset):
    """Sliding window dataset for sequence models."""
    def __init__(self, X_seq: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X_seq)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class AttentionLSTM(nn.Module):
    """LSTM with Bahdanau-style attention over time steps."""
    def __init__(self, input_dim, hidden_dim=64, n_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, n_layers, batch_first=True,
                            dropout=dropout if n_layers > 1 else 0)
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = (attn_weights * lstm_out).sum(dim=1)
        return self.fc(context).squeeze(-1)


class AttentionGRU(nn.Module):
    """GRU with identical attention mechanism for fair comparison."""
    def __init__(self, input_dim, hidden_dim=64, n_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0)
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        gru_out, _ = self.gru(x)
        attn_weights = torch.softmax(self.attention(gru_out), dim=1)
        context = (attn_weights * gru_out).sum(dim=1)
        return self.fc(context).squeeze(-1)


def create_sequences(df: pd.DataFrame, feature_cols: list,
                     target_col: str, seq_len: int = 8
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create sliding-window sequences per store.

    Returns (X_seq, y, original_indices) where X_seq has shape
    (N, seq_len, n_features).
    """
    sequences, targets, indices = [], [], []
    for _, sdata in df.groupby('store_id'):
        sdata = sdata.sort_values(['date', 'hour'])
        vals = sdata[feature_cols].values
        tgt = sdata[target_col].values
        idx = sdata.index.values
        for i in range(seq_len, len(vals)):
            sequences.append(vals[i - seq_len:i])
            targets.append(tgt[i])
            indices.append(idx[i])
    return np.array(sequences), np.array(targets), np.array(indices)


def train_sequence_model(model_class, input_dim, X_train, y_train, X_val, y_val,
                         hidden_dim=64, n_layers=2, dropout=0.2,
                         lr=1e-3, epochs=25, batch_size=512, name="model"):
    """Train an Attention-LSTM or Attention-GRU model.

    Returns (model, train_losses, val_losses).
    """
    model = model_class(input_dim, hidden_dim, n_layers, dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    train_ds = TimeSeriesDataset(X_train, y_train)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    train_losses, val_losses = [], []
    best_val = float('inf')
    best_state = None

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        n_batches = 0
        for xb, yb in train_dl:
            optimizer.zero_grad()
            pred = model(xb)
            loss = nn.MSELoss()(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        train_losses.append(avg_loss)

        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(torch.FloatTensor(X_val))
            val_loss = nn.MSELoss()(val_pred, torch.FloatTensor(y_val)).item()
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # Restore best
    if best_state is not None:
        model.load_state_dict(best_state)

    return model, train_losses, val_losses


def predict_sequence(model, X_seq):
    """Run inference with a trained sequence model."""
    model.eval()
    with torch.no_grad():
        pred = model(torch.FloatTensor(X_seq))
    return pred.numpy().clip(0)


# ── XGBoost Quantile (for capacity projection intervals) ────

class OrdersForecaster:
    """Hourly order prediction with quantile intervals.

    Uses XGBoost reg:quantileerror for 10th/50th/90th percentiles.
    The median (p50) is the point prediction; p90 is for capacity worst-case.
    """

    def __init__(self, feature_cols: list):
        self.feature_cols = feature_cols
        self.models = {}
        self.best_params = {}
        self.metrics = {}
        self.lr_model = None
        self.rf_model = None
        self.lr_metrics = {}
        self.rf_metrics = {}

    def fit_baselines(self, X_train: np.ndarray, y_train: np.ndarray,
                      X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        self.lr_model = LinearRegression()
        self.lr_model.fit(X_train, y_train)
        y_lr = self.lr_model.predict(X_test)
        self.lr_metrics = _compute_metrics(y_test, y_lr, "LR")

        self.rf_model = RandomForestRegressor(
            n_estimators=200, max_depth=8, n_jobs=-1, random_state=42
        )
        self.rf_model.fit(X_train, y_train)
        y_rf = self.rf_model.predict(X_test)
        self.rf_metrics = _compute_metrics(y_test, y_rf, "RF")

        return {"lr": self.lr_metrics, "rf": self.rf_metrics}

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_test: np.ndarray, y_test: np.ndarray,
            quantiles: Tuple[float, ...] = (0.10, 0.50, 0.90)) -> Dict:
        param_grid = {
            "max_depth": [5, 6, 7],
            "learning_rate": [0.05, 0.08, 0.12],
            "n_estimators": [300, 400],
            "subsample": [0.8],
            "colsample_bytree": [0.8],
        }

        for q in sorted(quantiles):
            log.info(f"Fitting quantile={q}")
            model = xgb.XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=q,
                n_jobs=-1, tree_method="hist",
            )

            if q == 0.50:
                gs = GridSearchCV(
                    model, param_grid, cv=3,
                    scoring="neg_mean_absolute_error",
                    verbose=0, n_jobs=-1,
                )
                gs.fit(X_train, y_train)
                self.models[q] = gs.best_estimator_
                self.best_params[q] = gs.best_params_
            else:
                params = self.best_params.get(0.50, {
                    "max_depth": 6, "learning_rate": 0.08, "n_estimators": 400,
                })
                model.set_params(**params)
                model.fit(X_train, y_train)
                self.models[q] = model
                self.best_params[q] = params

        preds = self.predict(X_test)
        self.metrics = _compute_metrics(y_test, preds["p50"], "XGB_median")
        self.metrics["coverage_90"] = float(
            np.mean((y_test >= preds["p10"]) & (y_test <= preds["p90"]))
        )

        return self.metrics

    def predict(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        return {
            f"p{int(q * 100)}": model.predict(X).clip(0)
            for q, model in self.models.items()
        }

    def save(self, path: Optional[Path] = None):
        path = path or ARTIFACTS_DIR / "orders"
        path.mkdir(parents=True, exist_ok=True)
        for q, model in self.models.items():
            with open(path / f"orders_q{int(q * 100)}.pkl", "wb") as f:
                pickle.dump(model, f)
        with open(path / "metrics.json", "w") as f:
            json.dump(self.metrics, f, indent=2, default=str)


class PickupsForecaster:
    """XGBoost pickup baseline (used for v1 comparison before Prophet)."""

    def __init__(self, feature_cols: list):
        self.feature_cols = feature_cols
        self.model = None
        self.best_params = {}
        self.metrics = {}

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        param_grid = {
            "max_depth": [5, 6, 7],
            "learning_rate": [0.05, 0.08, 0.12],
            "n_estimators": [300, 400],
            "subsample": [0.8],
            "colsample_bytree": [0.8],
        }
        model = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_jobs=-1, tree_method="hist",
        )
        gs = GridSearchCV(
            model, param_grid, cv=3,
            scoring="neg_mean_absolute_error",
            verbose=0, n_jobs=-1,
        )
        gs.fit(X_train, y_train)
        self.model = gs.best_estimator_
        self.best_params = gs.best_params_

        y_pred = self.model.predict(X_test).clip(0)
        self.metrics = _compute_metrics(y_test, y_pred, "Pickups_XGB")
        return self.metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X).clip(0)

    def save(self, path: Optional[Path] = None):
        path = path or ARTIFACTS_DIR / "pickups"
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "pickups_model.pkl", "wb") as f:
            pickle.dump(self.model, f)
        with open(path / "metrics.json", "w") as f:
            json.dump(self.metrics, f, indent=2, default=str)
