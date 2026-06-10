"""
All-in-one deep-learning HAR pipeline (single file, self-contained).

Hierarchical model that complements the tabular GBDT:
  1. window  : InceptionTime-1D CNN over the raw 300x6 sequence + physics-derived
               channels. Subject-independent GroupKFold, class-balanced focal
               loss, sensor-rotation augmentation.
  2. pretrain: masked-reconstruction SSL on train+test (unlabeled, transductive)
               to warm-start the encoder.
  3. seq     : Transformer over each user's ordered sequence of per-window
               probabilities — a discriminative alternative to HMM smoothing.

Each training stage writes data/preds/*.npz compatible with scripts/eval_honest.py
and scripts/smooth.py. An `eval` subcommand (honest nested macro-F1) is included
here too so this file is fully standalone.

SETUP (GPU machine):
  pip install numpy pandas scikit-learn torch   # torch build matching your CUDA
  python3 scripts/dl_all.py data                # cache raw arrays

RUN:
  python3 scripts/dl_all.py pretrain --epochs 100
  python3 scripts/dl_all.py window --init data/dl_cache/ssl_encoder.pt --epochs 60
  python3 scripts/dl_all.py eval   --artifact data/preds/dl_window.npz
  python3 scripts/dl_all.py seq    --artifact data/preds/dl_window.npz
  python3 scripts/dl_all.py eval   --artifact data/preds/dl_window_seq.npz
"""

import argparse
import glob
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix

# ============================================================================
# constants
# ============================================================================
SEQ_LEN = 300
RAW_COLS = ["mean_x", "mean_y", "mean_z", "std_x", "std_y", "std_z"]
N_RAW = 6
N_CHANNELS = 15
NUM_CLASSES = 6
N_FOLDS = 5
SEED = 42
EPS = 1e-8
PAD_LABEL = -100

TRAIN_GLOB = "data/train/train/User_*/*.csv"
TEST_GLOB = "data/test/test/User_*/*.csv"
CACHE_DIR = "data/dl_cache"
PRED_DIR = "data/preds"
SSL_OUT = "data/dl_cache/ssl_encoder.pt"
AUG = dict(rot_angle=0.5, jitter=0.02, scale=0.1, rotate_std=False)


def set_seed(s=SEED):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================================
# threshold tuning (inlined; capped at 3x to avoid OOF overfitting)
# ============================================================================
def apply_weights(proba, w):
    return (proba * w).argmax(1)


def tune_weights(proba, y, n_classes=NUM_CLASSES, grid=None, rounds=6):
    if grid is None:
        grid = np.array([0.5, 0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 2.5, 3.0])
    w = np.ones(n_classes)
    best = f1_score(y, apply_weights(proba, w), average="macro")
    for _ in range(rounds):
        improved = False
        for c in range(n_classes):
            base = w.copy()
            best_wc = w[c]
            for g in grid:
                base[c] = g
                f1 = f1_score(y, apply_weights(proba, base), average="macro")
                if f1 > best:
                    best, best_wc, improved = f1, g, True
            w[c] = best_wc
        if not improved:
            break
    return w, best


# ============================================================================
# data: raw loading, derived channels, augmentation, standardization
# ============================================================================
def build_raw(split, use_cache=True):
    cache = os.path.join(CACHE_DIR, f"{split}_raw.npz")
    if use_cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return d["X"], (None if split == "test" else d["y"]), d["users"], d["file_ids"]
    pattern = TRAIN_GLOB if split == "train" else TEST_GLOB
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files for split={split} ({pattern})")
    X, ys, users, fids = [], [], [], []
    for f in files:
        df = pd.read_csv(f).sort_values("index")
        arr = df[RAW_COLS].to_numpy(dtype=np.float32)
        if len(arr) < SEQ_LEN:
            arr = np.vstack([arr, np.zeros((SEQ_LEN - len(arr), N_RAW), np.float32)])
        else:
            arr = arr[:SEQ_LEN]
        X.append(arr)
        users.append(os.path.basename(os.path.dirname(f)))
        fids.append(int(df["file_id"].iloc[0]))
        ys.append(int(df["label"].iloc[0]) if "label" in df.columns else -1)
    X = np.stack(X)
    y = np.array(ys, dtype=np.int64)
    users = np.array(users)
    fids = np.array(fids, dtype=np.int64)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(cache, X=X, y=y, users=users, file_ids=fids)
    print(f"[{split}] {len(files)} files -> X={X.shape}  (cached {cache})")
    return X, (None if split == "test" else y), users, fids


def compute_derived(raw):
    """raw: (B,6,T) -> (B,15,T) with magnitudes, orientation angles, motion fracs."""
    mx, my, mz = raw[:, 0], raw[:, 1], raw[:, 2]
    sx, sy, sz = raw[:, 3], raw[:, 4], raw[:, 5]
    mean_mag = torch.sqrt(mx ** 2 + my ** 2 + mz ** 2 + EPS)
    std_mag = torch.sqrt(sx ** 2 + sy ** 2 + sz ** 2 + EPS)
    mean_dev = mean_mag - 1.0
    ang_x = torch.acos(torch.clamp(mx / (mean_mag + EPS), -1, 1))
    ang_y = torch.acos(torch.clamp(my / (mean_mag + EPS), -1, 1))
    ang_z = torch.acos(torch.clamp(mz / (mean_mag + EPS), -1, 1))
    mfx, mfy, mfz = sx / (std_mag + EPS), sy / (std_mag + EPS), sz / (std_mag + EPS)
    extra = torch.stack([mean_mag, std_mag, mean_dev, ang_x, ang_y, ang_z,
                         mfx, mfy, mfz], dim=1)
    return torch.cat([raw, extra], dim=1)


def _random_rotations(B, max_angle, dev):
    axis = torch.randn(B, 3, device=dev)
    axis = axis / (axis.norm(dim=1, keepdim=True) + EPS)
    angle = (torch.rand(B, device=dev) * 2 - 1) * max_angle
    ax, ay, az = axis[:, 0], axis[:, 1], axis[:, 2]
    zero = torch.zeros(B, device=dev)
    K = torch.stack([torch.stack([zero, -az, ay], 1),
                     torch.stack([az, zero, -ax], 1),
                     torch.stack([-ay, ax, zero], 1)], 1)
    I = torch.eye(3, device=dev).unsqueeze(0).expand(B, 3, 3)
    s = torch.sin(angle).view(B, 1, 1)
    c = torch.cos(angle).view(B, 1, 1)
    return I + s * K + (1 - c) * torch.bmm(K, K)


def augment_raw(raw, rot_angle=0.5, jitter=0.02, scale=0.1, rotate_std=False):
    B, _, T = raw.shape
    dev = raw.device
    out = raw.clone()
    if scale > 0:
        out = out * (1.0 + (torch.rand(B, 1, 1, device=dev) * 2 - 1) * scale)
    if rot_angle > 0:
        R = _random_rotations(B, rot_angle, dev)
        out[:, 0:3] = torch.einsum("bij,bjt->bit", R, out[:, 0:3])
        if rotate_std:
            out[:, 3:6] = torch.einsum("bij,bjt->bit", R, out[:, 3:6])
    if jitter > 0:
        out = out + torch.randn_like(out) * jitter
    return out


def channel_stats(X_raw, dev, batch=512):
    s = torch.zeros(N_CHANNELS, device=dev)
    ss = torch.zeros(N_CHANNELS, device=dev)
    cnt = 0
    for i in range(0, len(X_raw), batch):
        raw = torch.from_numpy(X_raw[i:i + batch]).to(dev).transpose(1, 2)
        d = compute_derived(raw)
        s += d.sum(dim=(0, 2))
        ss += (d ** 2).sum(dim=(0, 2))
        cnt += d.shape[0] * d.shape[2]
    mean = s / cnt
    std = torch.sqrt(torch.clamp(ss / cnt - mean ** 2, min=1e-6))
    return mean, std


def prepare_batch(raw, mean, std, train, aug_cfg=None):
    dev = mean.device
    raw = (torch.from_numpy(raw) if isinstance(raw, np.ndarray) else raw).to(dev)
    raw = raw.transpose(1, 2).contiguous()
    if train and aug_cfg:
        raw = augment_raw(raw, **aug_cfg)
    d = compute_derived(raw)
    return (d - mean.view(1, -1, 1)) / std.view(1, -1, 1)


class SeqDataset(Dataset):
    def __init__(self, X_raw, y=None):
        self.X, self.y = X_raw, y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i])
        return x, (-1 if self.y is None else int(self.y[i]))


# ============================================================================
# models
# ============================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha if alpha is not None else None)

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=1)
        logpt = logp.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = logpt.exp()
        loss = -((1 - pt) ** self.gamma) * logpt
        if self.alpha is not None:
            loss = loss * self.alpha.gather(0, target)
        return loss.mean()


class InceptionModule(nn.Module):
    def __init__(self, in_ch, nb_filters=32, kernel_sizes=(39, 19, 9),
                 bottleneck=32, use_bottleneck=True):
        super().__init__()
        self.use_bottleneck = use_bottleneck and in_ch > 1
        bc = bottleneck if self.use_bottleneck else in_ch
        if self.use_bottleneck:
            self.bottleneck = nn.Conv1d(in_ch, bottleneck, 1, bias=False)
        self.convs = nn.ModuleList([nn.Conv1d(bc, nb_filters, k, padding=k // 2, bias=False)
                                    for k in kernel_sizes])
        self.maxpool = nn.MaxPool1d(3, stride=1, padding=1)
        self.pool_conv = nn.Conv1d(in_ch, nb_filters, 1, bias=False)
        self.bn = nn.BatchNorm1d(nb_filters * (len(kernel_sizes) + 1))
        self.act = nn.ReLU()

    def forward(self, x):
        inp = self.bottleneck(x) if self.use_bottleneck else x
        branches = [conv(inp) for conv in self.convs]
        branches.append(self.pool_conv(self.maxpool(x)))
        return self.act(self.bn(torch.cat(branches, dim=1)))


class InceptionTime1D(nn.Module):
    def __init__(self, in_ch=15, nb_filters=32, depth=6, n_classes=6,
                 kernel_sizes=(39, 19, 9), dropout=0.2):
        super().__init__()
        self.depth = depth
        out_ch = nb_filters * (len(kernel_sizes) + 1)
        self.blocks = nn.ModuleList()
        self.shortcuts = nn.ModuleList()
        cur = in_ch
        for d in range(depth):
            self.blocks.append(InceptionModule(cur, nb_filters, kernel_sizes))
            if d % 3 == 2:
                res_in = in_ch if d == 2 else out_ch
                self.shortcuts.append(nn.Sequential(
                    nn.Conv1d(res_in, out_ch, 1, bias=False), nn.BatchNorm1d(out_ch)))
            cur = out_ch
        self.emb_dim = out_ch
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(out_ch, n_classes)

    def forward_map(self, x):
        res, out, si = x, x, 0
        for d in range(self.depth):
            out = self.blocks[d](out)
            if d % 3 == 2:
                out = F.relu(out + self.shortcuts[si](res))
                res, si = out, si + 1
        return out

    def forward(self, x):
        fmap = self.forward_map(x)
        emb = fmap.mean(dim=2) + fmap.amax(dim=2)
        return self.head(self.dropout(emb)), emb


class ReconDecoder(nn.Module):
    def __init__(self, in_ch, n_out=15):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(in_ch, in_ch, 3, padding=1), nn.ReLU(),
                                 nn.Conv1d(in_ch, n_out, 1))

    def forward(self, fmap):
        return self.net(fmap)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class CrossWindowTransformer(nn.Module):
    def __init__(self, in_dim=6, d_model=64, n_heads=4, n_layers=2,
                 n_classes=6, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 4, dropout,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x, pad_mask=None):
        h = self.pos(self.proj(x))
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        return self.head(h)


# ============================================================================
# stage: window encoder
# ============================================================================
@torch.no_grad()
def _predict_window(model, X_raw, idx, mean, std, dev, bs=256):
    model.eval()
    probs = np.zeros((len(idx), NUM_CLASSES), np.float32)
    for i in range(0, len(idx), bs):
        sl = idx[i:i + bs]
        logits, _ = model(prepare_batch(X_raw[sl], mean, std, train=False))
        probs[i:i + bs] = torch.softmax(logits, 1).cpu().numpy()
    return probs


def _train_window_fold(Xtr, y, tr, va, Xte, mean, std, args, dev, alpha):
    model = InceptionTime1D(N_CHANNELS, args.filters, args.depth, NUM_CLASSES,
                            dropout=args.dropout).to(dev)
    if args.init and os.path.exists(args.init):
        print("    warm-start:", model.load_state_dict(
            torch.load(args.init, map_location=dev), strict=False))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = FocalLoss(alpha=alpha.to(dev), gamma=args.gamma)
    loader = DataLoader(Subset(SeqDataset(Xtr, y), tr.tolist()), batch_size=args.batch,
                        shuffle=True, num_workers=args.workers)
    best_f1, best_state, bad = -1.0, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            logits, _ = model(prepare_batch(xb, mean, std, train=True, aug_cfg=AUG))
            loss = crit(logits, yb)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        f1 = f1_score(y[va], _predict_window(model, Xtr, va, mean, std, dev).argmax(1),
                      average="macro")
        if f1 > best_f1:
            best_f1, bad = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or ep == 1:
            print(f"    epoch {ep:3d}  val macro-F1={f1:.4f}  best={best_f1:.4f}")
        if bad >= args.patience:
            print(f"    early stop @ {ep} (best {best_f1:.4f})")
            break
    model.load_state_dict(best_state)
    oof = _predict_window(model, Xtr, va, mean, std, dev)
    test = _predict_window(model, Xte, np.arange(len(Xte)), mean, std, dev)
    return oof, test, best_f1


def cmd_window(args):
    set_seed(); dev = device()
    print(f"device={dev}  args={vars(args)}")
    Xtr, y, tr_users, tr_fids = build_raw("train")
    Xte, _, te_users, te_fids = build_raw("test")
    mean, std = channel_stats(Xtr, dev)
    print(f"train {Xtr.shape}  test {Xte.shape}  classes={np.bincount(y)}")
    freq = np.bincount(y, minlength=NUM_CLASSES) / len(y)
    alpha = torch.tensor((1.0 / freq) / (1.0 / freq).sum() * NUM_CLASSES, dtype=torch.float32)
    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof_pred = np.zeros((len(y), NUM_CLASSES), np.float32)
    test_pred = np.zeros((len(Xte), NUM_CLASSES), np.float32)
    for fold, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y, groups=tr_users)):
        print(f"\n=== fold {fold} (val users={len(set(tr_users[va]))}) ===")
        oof, test, f1 = _train_window_fold(Xtr, y, tr, va, Xte, mean, std, args, dev, alpha)
        oof_pred[va] = oof
        test_pred += test / N_FOLDS
        print(f"  fold {fold} best val macro-F1={f1:.4f}")
    macro = f1_score(y, oof_pred.argmax(1), average="macro")
    print(f"\n=== OOF macro-F1 (argmax): {macro:.4f} ===")
    print("per-class F1:", np.round(f1_score(y, oof_pred.argmax(1), average=None), 3))
    w, tuned = tune_weights(oof_pred, y)
    print(f"OOF macro-F1 (tuned, capped): {tuned:.4f}  weights={np.round(w,2)}")
    _save_artifact("dl_window", oof_pred, y, tr_users, tr_fids, test_pred, te_users, te_fids, w)


# ============================================================================
# stage: SSL pretraining
# ============================================================================
def _make_mask(B, T, dev, n_spans=5, span=20):
    m = torch.zeros(B, 1, T, dtype=torch.bool, device=dev)
    starts = torch.randint(0, max(T - span, 1), (B, n_spans), device=dev)
    for k in range(n_spans):
        for off in range(span):
            idx = (starts[:, k] + off).clamp(max=T - 1)
            m[torch.arange(B, device=dev), 0, idx] = True
    return m


def cmd_pretrain(args):
    set_seed(); dev = device()
    print(f"device={dev}  args={vars(args)}")
    Xtr, _, _, _ = build_raw("train")
    Xte, _, _, _ = build_raw("test")
    X = np.concatenate([Xtr, Xte], axis=0)
    mean, std = channel_stats(Xtr, dev)
    print(f"pretrain pool: {X.shape}")
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=args.batch,
                        shuffle=True, num_workers=args.workers, drop_last=True)
    enc = InceptionTime1D(N_CHANNELS, args.filters, args.depth).to(dev)
    dec = ReconDecoder(enc.emb_dim, N_CHANNELS).to(dev)
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    for ep in range(1, args.epochs + 1):
        enc.train(); dec.train()
        tot, nb = 0.0, 0
        for (xb,) in loader:
            d = prepare_batch(xb.to(dev), mean, std, train=False)
            mask = _make_mask(d.size(0), d.size(2), dev, args.n_spans, args.span)
            recon = dec(enc.forward_map(d.masked_fill(mask, 0.0)))
            loss = ((recon - d) ** 2)[mask.expand_as(d)].mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"epoch {ep:3d}  masked-MSE={tot / nb:.4f}")
    os.makedirs(os.path.dirname(SSL_OUT), exist_ok=True)
    torch.save(enc.state_dict(), SSL_OUT)
    print(f"encoder weights -> {SSL_OUT}")


# ============================================================================
# stage: cross-window transformer
# ============================================================================
def _build_sessions(probs, y, users, fids, user_subset):
    sessions = []
    for u in user_subset:
        m = np.where(users == u)[0]
        m = m[np.argsort(fids[m])]
        yy = (y[m] if y is not None else np.full(len(m), PAD_LABEL)).astype(np.int64)
        sessions.append((m, probs[m].astype(np.float32), yy))
    return sessions


def _collate(batch):
    T = max(len(b[1]) for b in batch)
    B, D = len(batch), batch[0][1].shape[1]
    x = torch.zeros(B, T, D)
    yb = torch.full((B, T), PAD_LABEL, dtype=torch.long)
    pad = torch.ones(B, T, dtype=torch.bool)
    metas = []
    for i, (idx, xs, ys) in enumerate(batch):
        t = len(xs)
        x[i, :t] = torch.from_numpy(xs)
        yb[i, :t] = torch.from_numpy(ys)
        pad[i, :t] = False
        metas.append((idx, t))
    return x, yb, pad, metas


@torch.no_grad()
def _predict_sessions(model, sessions, n_rows, dev, bs=16):
    model.eval()
    out = np.zeros((n_rows, NUM_CLASSES), np.float32)
    for x, yb, pad, metas in DataLoader(sessions, batch_size=bs, shuffle=False, collate_fn=_collate):
        prob = torch.softmax(model(x.to(dev), pad_mask=pad.to(dev)), dim=2).cpu().numpy()
        for i, (idx, t) in enumerate(metas):
            out[idx] = prob[i, :t]
    return out


def cmd_seq(args):
    set_seed(); dev = device()
    d = np.load(args.artifact, allow_pickle=True)
    oof, y = d["oof_pred"].astype(np.float32), d["y"]
    tr_users, tr_fids = d["tr_users"], d["tr_file_ids"]
    test_in, te_users, te_fids = d["test_pred"].astype(np.float32), d["te_users"], d["te_file_ids"]
    print(f"artifact {args.artifact}  base OOF macro-F1="
          f"{f1_score(y, oof.argmax(1), average='macro'):.4f}  device={dev}")
    freq = np.bincount(y, minlength=NUM_CLASSES) / len(y)
    cw = torch.tensor((1.0 / freq) / (1.0 / freq).sum() * NUM_CLASSES, dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=cw.to(dev), ignore_index=PAD_LABEL)
    uniq = np.unique(tr_users)
    gkf = GroupKFold(n_splits=N_FOLDS)
    oof_pred = np.zeros((len(y), NUM_CLASSES), np.float32)
    test_pred = np.zeros((len(test_in), NUM_CLASSES), np.float32)
    for fold, (tr_u, va_u) in enumerate(gkf.split(uniq, groups=uniq)):
        val_users = uniq[va_u]
        tr_sess = _build_sessions(oof, y, tr_users, tr_fids, uniq[tr_u])
        va_sess = _build_sessions(oof, y, tr_users, tr_fids, val_users)
        te_sess = _build_sessions(test_in, None, te_users, te_fids, np.unique(te_users))
        model = CrossWindowTransformer(NUM_CLASSES, args.d_model, args.heads,
                                       args.layers, NUM_CLASSES).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        loader = DataLoader(tr_sess, batch_size=args.batch, shuffle=True, collate_fn=_collate)
        best_f1, best_state = -1.0, None
        mask = np.isin(tr_users, val_users)
        for ep in range(1, args.epochs + 1):
            model.train()
            for x, yb, pad, _ in loader:
                logits = model(x.to(dev), pad_mask=pad.to(dev))
                loss = crit(logits.reshape(-1, NUM_CLASSES), yb.to(dev).reshape(-1))
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            vp = _predict_sessions(model, va_sess, len(y), dev)
            f1 = f1_score(y[mask], vp[mask].argmax(1), average="macro")
            if f1 > best_f1:
                best_f1 = f1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        oof_pred[mask] = _predict_sessions(model, va_sess, len(y), dev)[mask]
        test_pred += _predict_sessions(model, te_sess, len(test_in), dev) / N_FOLDS
        print(f"  fold {fold}: val macro-F1={best_f1:.4f} (val users={len(val_users)})")
    macro = f1_score(y, oof_pred.argmax(1), average="macro")
    print(f"\n=== cross-window OOF macro-F1 (argmax): {macro:.4f} ===")
    print("per-class F1:", np.round(f1_score(y, oof_pred.argmax(1), average=None), 3))
    w, tuned = tune_weights(oof_pred, y)
    print(f"OOF macro-F1 (tuned, capped): {tuned:.4f}  weights={np.round(w,2)}")
    base = os.path.splitext(os.path.basename(args.artifact))[0]
    _save_artifact(f"{base}_seq", oof_pred, y, tr_users, tr_fids, test_pred, te_users, te_fids, w)


# ============================================================================
# honest evaluation (nested GroupKFold tuning) + submission writer
# ============================================================================
def _honest_tuned(proba, y, users, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    pred = np.zeros(len(y), dtype=int)
    for tr, va in gkf.split(proba, y, groups=users):
        w, _ = tune_weights(proba[tr], y[tr])
        pred[va] = apply_weights(proba[va], w)
    return f1_score(y, pred, average="macro")


def cmd_eval(args):
    d = np.load(args.artifact, allow_pickle=True)
    oof, y, users = d["oof_pred"], d["y"], d["tr_users"]
    raw = f1_score(y, oof.argmax(1), average="macro")
    _, opt = tune_weights(oof, y)
    hon = _honest_tuned(oof, y, users)
    print(f"artifact: {args.artifact}")
    print(f"  argmax            : {raw:.4f}")
    print(f"  tuned (optimistic): {opt:.4f}")
    print(f"  tuned (HONEST)    : {hon:.4f}")
    print("per-class F1 (argmax):", np.round(f1_score(y, oof.argmax(1), average=None), 3))
    print("\n" + classification_report(y, oof.argmax(1), digits=3))
    print("confusion matrix (rows=true):\n", confusion_matrix(y, oof.argmax(1)))


def cmd_submit(args):
    """Write argmax + tuned submissions from a saved artifact's TEST probs."""
    d = np.load(args.artifact, allow_pickle=True)
    test_pred, te_fids = d["test_pred"], d["te_file_ids"]
    w = d["weights"]
    os.makedirs("submissions", exist_ok=True)
    base = os.path.splitext(os.path.basename(args.artifact))[0]
    for tag, pred in [("argmax", test_pred.argmax(1)), ("tuned", apply_weights(test_pred, w))]:
        sub = pd.DataFrame({"Id": te_fids, "Label": pred}).sort_values("Id")
        path = f"submissions/submission_{base}_{tag}.csv"
        sub.to_csv(path, index=False)
        print(f"submission ({tag}) -> {path}  label dist:",
              np.bincount(pred, minlength=NUM_CLASSES))


def _save_artifact(name, oof, y, tru, trf, tep, teu, tef, w):
    os.makedirs(PRED_DIR, exist_ok=True)
    art = os.path.join(PRED_DIR, f"{name}.npz")
    np.savez(art, oof_pred=oof, y=y, tr_users=tru, tr_file_ids=trf,
             test_pred=tep, te_users=teu, te_file_ids=tef, weights=w)
    print(f"artifact -> {art}")


# ============================================================================
# CLI
# ============================================================================
def main():
    p = argparse.ArgumentParser(description="All-in-one DL HAR pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("data", help="build/caches raw sequence arrays")

    sp = sub.add_parser("pretrain", help="SSL masked-reconstruction pretraining")
    sp.add_argument("--epochs", type=int, default=100)
    sp.add_argument("--batch", type=int, default=128)
    sp.add_argument("--lr", type=float, default=1e-3)
    sp.add_argument("--filters", type=int, default=32)
    sp.add_argument("--depth", type=int, default=6)
    sp.add_argument("--span", type=int, default=20)
    sp.add_argument("--n_spans", type=int, default=5)
    sp.add_argument("--workers", type=int, default=4)

    sp = sub.add_parser("window", help="stage 1: within-window CNN")
    sp.add_argument("--epochs", type=int, default=50)
    sp.add_argument("--batch", type=int, default=64)
    sp.add_argument("--lr", type=float, default=1e-3)
    sp.add_argument("--filters", type=int, default=32)
    sp.add_argument("--depth", type=int, default=6)
    sp.add_argument("--dropout", type=float, default=0.2)
    sp.add_argument("--gamma", type=float, default=2.0)
    sp.add_argument("--patience", type=int, default=10)
    sp.add_argument("--workers", type=int, default=4)
    sp.add_argument("--init", type=str, default="")

    sp = sub.add_parser("seq", help="stage 3: cross-window transformer")
    sp.add_argument("--artifact", default="data/preds/dl_window.npz")
    sp.add_argument("--epochs", type=int, default=60)
    sp.add_argument("--lr", type=float, default=1e-3)
    sp.add_argument("--d_model", type=int, default=64)
    sp.add_argument("--layers", type=int, default=2)
    sp.add_argument("--heads", type=int, default=4)
    sp.add_argument("--batch", type=int, default=16)

    sp = sub.add_parser("eval", help="honest nested macro-F1 of an artifact")
    sp.add_argument("--artifact", required=True)

    sp = sub.add_parser("submit", help="write submissions from an artifact's test probs")
    sp.add_argument("--artifact", required=True)

    args = p.parse_args()
    if args.cmd == "data":
        build_raw("train", use_cache=False)
        build_raw("test", use_cache=False)
    elif args.cmd == "pretrain":
        cmd_pretrain(args)
    elif args.cmd == "window":
        cmd_window(args)
    elif args.cmd == "seq":
        cmd_seq(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "submit":
        cmd_submit(args)


if __name__ == "__main__":
    main()
