"""
src/models/lstm_model.py
─────────────────────────
PyTorch LSTM for per-minute demand forecasting.

Key fix vs v1: z-score normalization of the input series before training
and denormalization on output.
Key fix vs v2: Corrected windowing target to predict exact future steps 
instead of moving averages, and swapped ReLU for LeakyReLU to prevent 
gradient collapse on out-of-distribution low demand.
"""

from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


# ── data utilities ──────────────────────────────────────────────────────────────

# FIX 3: Changed default 'ahead' from 15 to 1 to align with the rolling forecast logic
def make_windows(series: np.ndarray, past: int = 60, ahead: int = 1):
    X, y = [], []
    for i in range(past, len(series) - ahead + 1):
        X.append(series[i - past: i])
        # FIX 1: Predict the exact future step, not the mean of the window
        y.append(series[i + ahead - 1])
    X = np.array(X, dtype=np.float32)[:, :, None]
    y = np.array(y, dtype=np.float32)
    return X, y


class _SeqDS(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i): return self.X[i], self.y[i]


# ── model ───────────────────────────────────────────────────────────────────────

class LSTMRegressor(nn.Module):
    def __init__(self, input_size=1, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden,
            num_layers=2, batch_first=True, dropout=0.1
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 32),
            # FIX 2: Swap ReLU for LeakyReLU to prevent dead zones when demand drops
            nn.LeakyReLU(0.1),
            nn.Linear(32, 1),
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


# ── training ────────────────────────────────────────────────────────────────────

# FIX 3: Changed default 'ahead' from 15 to 1 here as well
def train_lstm(df, past=60, ahead=1, epochs=20, batch_size=256,
               lr=1e-3, hidden=64, device=None):
    if device is None:
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available()
                  else "cpu")
    print(f"[LSTM] Using device: {device}")

    raw = df["req_per_min"].values.astype("float32")

    # ── z-score normalize on training data ────────────────────────────────────
    mean_ = float(raw.mean())
    std_  = float(raw.std()) + 1e-8
    series = (raw - mean_) / std_
    print(f"[LSTM] Normalization  mean={mean_:.2f}  std={std_:.2f}")

    X, y = make_windows(series, past=past, ahead=ahead)
    if len(X) < 2:
        raise ValueError("Not enough data for windows.")

    split = int(len(X) * 0.8)
    dl_tr  = DataLoader(_SeqDS(X[:split],  y[:split]),  batch_size=batch_size, shuffle=True)
    dl_val = DataLoader(_SeqDS(X[split:],  y[split:]),  batch_size=batch_size, shuffle=False)

    model     = LSTMRegressor(input_size=1, hidden=hidden).to(device)
    opt       = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn   = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    opt, mode="min", factor=0.5, patience=3)

    best_val, best_state = float("inf"), None

    for epoch in range(epochs):
        model.train()
        tr_loss = 0.0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            tr_loss += loss.item() * xb.size(0)
        tr_loss /= len(dl_tr.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in dl_val:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += loss_fn(model(xb), yb).item() * xb.size(0)
        val_loss /= max(1, len(dl_val.dataset))
        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val   = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"[LSTM] epoch {epoch+1:>3}/{epochs}  "
                  f"train_rmse={((tr_loss**0.5)*std_):.2f}  "
                  f"val_rmse={((val_loss**0.5)*std_):.2f} req/min")

    if best_state:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print(f"[LSTM] Best val_rmse = {(best_val**0.5)*std_:.2f} req/min")

    return model, {"past": past, "ahead": ahead, "device": device,
                   "mean_": mean_, "std_": std_}


# ── rolling forecast ─────────────────────────────────────────────────────────

def forecast_lstm_rolling(model, df_train, df_test, cfg):
    """Rolling forecast over entire test set using actual observations as history."""
    device = cfg["device"]
    past   = cfg["past"]
    mean_  = cfg["mean_"]
    std_   = cfg["std_"]

    full_raw    = np.concatenate([
        df_train["req_per_min"].values.astype("float32"),
        df_test["req_per_min"].values.astype("float32"),
    ])
    full_series = (full_raw - mean_) / std_
    train_len   = len(df_train)

    yhats = []
    model.eval()
    with torch.no_grad():
        for i in range(len(df_test)):
            g = train_len + i
            if g < past:
                yhats.append(float(mean_))
                continue
            window = full_series[g - past: g].reshape(1, past, 1)
            x_t    = torch.from_numpy(window).to(device)
            yhat   = float(model(x_t).cpu().numpy()[0]) * std_ + mean_
            yhats.append(max(0.0, yhat))

    result = df_test[["timestamp"]].copy().reset_index(drop=True)
    result["yhat"]       = yhats
    result["yhat_upper"] = [v * 1.20 for v in yhats]
    result["yhat_lower"] = [v * 0.80 for v in yhats]
    return result