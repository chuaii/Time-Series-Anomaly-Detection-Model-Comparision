"""KAN-AD training and chronological score export for the EECS 6412 comparison.

Model and training loop adapted from https://github.com/CSTCloudOps/KAN-AD
using the team's midterm implementation. See README for the data and protocol.
"""
from pathlib import Path
import random

import numpy as np
import torch as th
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from series_data import kan_inputs, local_path

# Authors' hyperparameters (kanad/config.toml, [Model_Params.Default])
AUTHOR_PARAMS = dict(window=96, order=2, batch_size=1024, epochs=100, lr=0.01)
EARLY_STOP_PATIENCE = 3          # authors: EarlyStoppingTorch(patience=3)
EARLY_STOP_DELTA = 1e-4          # authors: EarlyStoppingTorch default delta
VALID_FRACTION_OF_TRAIN = 0.2    # authors: valid_proportion = 0.2

class KANADModel(nn.Module):
    def __init__(self, window: int, order: int, *args, **kwargs) -> None:
        super().__init__()
        self.window = window
        self.order = order
        self.channels = 2 * self.order + 1
        self.register_buffer(
            "orders",
            self._create_custom_periodic_cosine().unsqueeze(0),  # (1, order, window)
        )
        self.out_conv = nn.Conv1d(self.channels, 1, 1, bias=False)
        self.act = nn.GELU()
        self.bn1 = nn.BatchNorm1d(self.channels)
        self.bn3 = nn.BatchNorm1d(1)
        self.bn2 = nn.BatchNorm1d(self.channels)
        self.init_conv = nn.Conv1d(self.channels, self.channels, 3, 1, 1, bias=False)
        self.inner_conv = nn.Conv1d(self.channels, self.channels, 3, 1, 1, bias=False)
        self.final_conv = nn.Conv1d(1, 1, window, padding=0, stride=1, dilation=1)

    def forward(
        self, x: th.Tensor, *args, **kwargs
    ) -> th.Tensor | tuple[th.Tensor, th.Tensor]:
        res = []
        res.append(x.unsqueeze(1))
        ff = th.concat(
            [self.orders.repeat(x.size(0), 1, 1)]  # type: ignore
            + [th.cos(order * x.unsqueeze(1)) for order in range(1, self.order + 1)]
            + [x.unsqueeze(1)],
            dim=1,
        )  # batch,self.channel,window
        res.append(ff)
        ff = self.init_conv(ff)
        ff = self.bn1(ff)
        ff = self.act(ff)
        ff = self.inner_conv(ff) + res.pop()
        ff = self.bn2(ff)
        ff = self.act(ff)
        ff = self.out_conv(ff) + res.pop()
        ff = self.bn3(ff)
        ff = self.act(ff)
        ff = self.final_conv(ff)
        return ff.squeeze(1)

    def _create_custom_periodic_cosine(self) -> th.Tensor:
        pl = [i for i in range(1, self.order + 1)]
        result = th.empty(self.order, self.window, dtype=th.float32)
        for i, p in enumerate(pl):
            range_value = th.arange(self.window, dtype=th.float32)
            result[i, :] = th.cos(2 * th.pi * range_value * p / self.window)
        return result

def preprocess_authors(values, train_end):
    """Authors' preprocessing: z-score (training-partition statistics), then
    first-order differencing with edge padding (diff_order = 1)."""
    x = np.asarray(values, dtype=np.float64)
    mu = x[:train_end].mean()
    sd = x[:train_end].std()
    sd = sd if sd >= 1e-8 else 1.0
    z = (x - mu) / sd
    d = np.pad(z, (0, 1), "edge") - np.pad(z, (1, 0), "edge")
    return d[:-1]


def next_step_windows(d, lo, hi, T, allow_context):
    """(window of T past values, next value) for target positions in [lo, hi).
    allow_context=False: the whole window stays inside [lo, hi) (training).
    allow_context=True : the window may reach back before lo (validation, test)."""
    first = max(lo if allow_context else lo + T, T)
    if first >= hi:
        return np.empty((0, T)), np.empty((0,)), np.empty((0,), dtype=int)
    idx = np.arange(first, hi)
    view = np.lib.stride_tricks.sliding_window_view(d, T)
    X = np.ascontiguousarray(view[idx - T])
    return X, d[idx], idx

class EarlyStopping:
    """Same logic as the authors' EarlyStoppingTorch with save_path=None
    (no checkpoint restore; training simply stops)."""
    def __init__(self, patience=EARLY_STOP_PATIENCE, delta=EARLY_STOP_DELTA):
        self.patience, self.delta = patience, delta
        self.counter, self.best_score, self.early_stop = 0, None, False

    def __call__(self, val_loss):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


def fit_kanad(d, train_end, params, device):
    T = params["window"]
    split_idx = int(train_end * VALID_FRACTION_OF_TRAIN)
    n_sub = train_end - split_idx
    Xtr, ytr, _ = next_step_windows(d, 0, n_sub, T, allow_context=False)
    Xva, yva, _ = next_step_windows(d, n_sub, train_end, T, allow_context=False)
    if Xtr.shape[0] == 0:
        raise ValueError(f"no training windows (training part too short for T={T}).")

    model = KANADModel(window=T, order=params["order"]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=params["lr"])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.75)
    loss_fn = nn.MSELoss()
    stopper = EarlyStopping()

    xt = th.tensor(Xtr, dtype=th.float32); yt = th.tensor(ytr, dtype=th.float32).unsqueeze(1)
    train_loader = DataLoader(TensorDataset(xt, yt), batch_size=params["batch_size"], shuffle=True)
    use_valid = Xva.shape[0] > 0
    if use_valid:
        xv = th.tensor(Xva, dtype=th.float32); yv = th.tensor(yva, dtype=th.float32).unsqueeze(1)
        valid_loader = DataLoader(TensorDataset(xv, yv), batch_size=params["batch_size"], shuffle=False)

    for epoch in range(1, params["epochs"] + 1):
        model.train(mode=True)
        avg_train = 0.0
        for x, target in train_loader:
            x, target = x.to(device), target.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), target)
            loss.backward()
            optimizer.step()
            avg_train += loss.cpu().item()
        avg_train /= max(len(train_loader), 1)

        if use_valid:
            model.eval()
            avg_valid = 0.0
            with th.no_grad():
                for x, target in valid_loader:
                    x, target = x.to(device), target.to(device)
                    avg_valid += loss_fn(model(x), target).cpu().item()
            monitored = avg_valid / max(len(valid_loader), 1)
        else:
            # Not covered by the authors' code: with too few points there are no
            # validation windows, so the training loss is monitored instead.
            monitored = avg_train
        scheduler.step()
        stopper(monitored)
        if stopper.early_stop:
            break
    return model, use_valid


def predict_kanad(model, X, device, batch_size):
    model.eval()
    out = []
    with th.no_grad():
        for i in range(0, X.shape[0], batch_size):
            xb = th.tensor(X[i:i + batch_size], dtype=th.float32).to(device)
            out.append(model(xb).cpu().numpy().reshape(-1))
    return np.concatenate(out) if out else np.empty(0)

def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)

def score_split(d, lo, hi, model, device):
    X, y, idx = next_step_windows(d, lo, hi, AUTHOR_PARAMS['window'], allow_context=True)
    if len(idx) != hi - lo or idx[0] != lo or idx[-1] != hi - 1:
        raise ValueError(f'Invalid target range [{lo}, {hi})')
    pred = predict_kanad(model, X, device, AUTHOR_PARAMS['batch_size'])
    scores = np.abs(pred - y)
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite KAN-AD score')
    return scores


def export(dataset, seeds, root, full=True):
    """Full runs overwrite the selected seeds. Keep demo runs in a separate folder."""
    device = 'cuda' if th.cuda.is_available() else 'cpu'
    for seed in seeds:
        # Preserve the original sorted NAB order and RNG stream.
        set_all_seeds(seed)
        folder = local_path(root) / dataset / f'seed{seed}'
        count = 0
        for sid, x, _, a, b in kan_inputs(dataset, full):
            if dataset == 'UCR':
                set_all_seeds(seed)
            d = preprocess_authors(x, a)
            model, _ = fit_kanad(d, a, AUTHOR_PARAMS, device)
            val = score_split(d, a, b, model, device)
            test = score_split(d, b, len(x), model, device)
            key = folder / sid.removesuffix('.csv')
            key.parent.mkdir(parents=True, exist_ok=True)
            np.save(f'{key}_val.npy', val)
            np.save(f'{key}_test.npy', test)
            count += 1
            if count <= 3 or count % 10 == 0:
                print(dataset, seed, count, sid)
        if full and count != {'NAB': 58, 'UCR': 203}[dataset]:
            raise ValueError(f'Unexpected series count for {dataset}: {count}')
        print('Saved', count, 'pairs in', folder)
