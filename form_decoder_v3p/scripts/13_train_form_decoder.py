#!/usr/bin/env python3
"""端到端形态序列解码模型：单词图 -> 字母形态 token 序列 -> Unicode 文字。

与 06_train.py 的区别：标签不是 Unicode 字符，而是
「字母+形态」token（含 NNBSP/MVS/FVS/标点）。模型因此显式输出
每个字母是词首/词中/词尾/独立形，解码时既能展示组成又能还原文字。
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model import CRNN  # noqa: E402
from mongolian_forms import tokens_to_text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def build_vocab(ann_files):
    c = Counter()
    for p in ann_files:
        with open(p, encoding="utf-8") as f:
            for line in f:
                c.update(json.loads(line)["tokens"])
    toks = sorted(c, key=lambda t: (-c[t], t))
    t2i = {t: i + 1 for i, t in enumerate(toks)}   # 0 = blank
    i2t = {i: t for t, i in t2i.items()}
    return t2i, i2t


class FormLineDataset(Dataset):
    def __init__(self, ann_path, data_root, t2i, img_h=48):
        self.samples = []
        self.t2i = t2i
        self.img_h = img_h
        with open(ann_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                # 兼容两种路径：
                #   旧 form_dataset: "dataset/images/x.png" -> 相对 data/
                #   新 merged_dataset: "images/x.png" -> 相对 data_dir
                rel = r["image"]
                p = Path(data_root) / rel
                if not p.exists():
                    p = ROOT / "data" / rel
                self.samples.append((str(p), r["tokens"], r["label"]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, toks, text = self.samples[i]
        im = Image.open(path).convert("L")
        # 竖排 -> 横排（与推理一致）
        if im.height > im.width:
            im = im.rotate(90, expand=True)
        a = np.asarray(im, dtype=np.float32) / 255.0
        if a.shape[0] > self.img_h:
            ratio = self.img_h / a.shape[0]
            im = im.resize((max(1, int(im.width * ratio)), self.img_h), Image.LANCZOS)
            a = np.asarray(im, dtype=np.float32) / 255.0
        if a.shape[0] < self.img_h:
            a = np.pad(a, ((0, self.img_h - a.shape[0]), (0, 0)), constant_values=1.0)
        x = torch.from_numpy(a[None, ...]).contiguous()
        y = torch.tensor([self.t2i[t] for t in toks], dtype=torch.long)
        return x, y


def collate(batch):
    xs, ys, ylens = [], [], []
    for x, y in batch:
        xs.append(x); ys.extend(y.tolist()); ylens.append(y.numel())
    maxw = max(x.shape[-1] for x in xs)
    xb = torch.stack([torch.nn.functional.pad(x, (0, maxw - x.shape[-1]), value=1.0) for x in xs])
    return (xb, torch.tensor(ys, dtype=torch.long), torch.tensor(ylens, dtype=torch.long),
            torch.tensor([x.shape[-1] // 4 for x in xs], dtype=torch.long))


def decode(logits, i2t):
    """贪心解码：CTC 折叠 + 去 blank。返回 token 列表。"""
    _, pred = logits.max(dim=-1)  # (T,)
    out, prev = [], -1
    for i in pred.tolist():
        if i != prev and i != 0:
            out.append(i2t.get(i, ""))
        prev = i
    return out


def evaluate(model, loader, i2t, device, max_samples=0):
    model.eval()
    pairs = []
    offset = 0
    with torch.no_grad():
        for x, _, _, _ in loader:
            logits = model(x.to(device))
            for i in range(x.size(0)):
                idx = offset + i
                if idx >= len(loader.dataset.samples):
                    break
                ref_toks = loader.dataset.samples[idx][1]
                ref_text = loader.dataset.samples[idx][2]
                hyp_toks = decode(logits[:, i, :].cpu(), i2t)
                pairs.append((ref_toks, hyp_toks, ref_text))
            offset += x.size(0)
            if max_samples and len(pairs) >= max_samples:
                pairs = pairs[:max_samples]
                break

    def lev(a, b):
        n, m = len(a), len(b)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1): dp[i][0] = i
        for j in range(m + 1): dp[0][j] = j
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1,
                               dp[i-1][j-1]+(a[i-1] != b[j-1]))
        return dp[n][m]

    tok_ed = sum(lev(r, h) for r, h, _ in pairs)
    tok_n = sum(len(r) for r, _, _ in pairs)
    exact = sum(1 for r, h, _ in pairs if r == h)
    text_exact = sum(1 for _, h, rt in pairs if tokens_to_text(h) == rt)
    return {
        "num_samples": len(pairs),
        "token_error_rate": round(tok_ed / max(tok_n, 1), 5),
        "token_exact_match": round(exact / max(len(pairs), 1), 5),
        "text_exact_match": round(text_exact / max(len(pairs), 1), 5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/form_dataset")
    ap.add_argument("--out-dir", default="outputs/form_decoder")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    dd = Path(args.data_dir)
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    ann = dd / "annotations"

    # 词表从所有 split 构建：标签词表多看几个 token 不算泄漏
    # （训练仍只用 train 图），但能避免 test 出现未知 token 导致评估崩溃。
    t2i, i2t = build_vocab([ann / "train.jsonl", ann / "val.jsonl", ann / "test.jsonl"])
    (outdir / "vocab.json").write_text(json.dumps({
        "t2i": t2i, "i2t": {str(k): v for k, v in i2t.items()},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("vocab size", len(t2i), flush=True)

    train_ds = FormLineDataset(ann / "train.jsonl", dd, t2i)
    val_ds = FormLineDataset(ann / "val.jsonl", dd, t2i)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          collate_fn=collate, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CRNN(len(t2i) + 1).to(device)
    crit = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=4, factor=0.5)

    history = []
    best_val = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y, ylens, ilens in train_dl:
            x = x.to(device)
            logits = model(x)                      # (T,B,C)
            tlen = ilens.to(device).clamp(max=logits.size(0))
            loss = crit(logits.log_softmax(2), y.to(device), tlen, ylens.to(device))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * x.size(0)
        met = evaluate(model, val_dl, i2t, device, max_samples=500)
        sched.step(met["token_error_rate"])
        history.append({"epoch": ep, "loss": total / len(train_ds), **met})
        print(f"ep{ep:03d} loss={history[-1]['loss']:.4f} "
              f"tok_err={met['token_error_rate']:.4f} "
              f"tok_exact={met['token_exact_match']:.4f} "
              f"text_exact={met['text_exact_match']:.4f}", flush=True)
        torch.save({"model": model.state_dict(), "t2i": t2i, "epoch": ep},
                   outdir / "last.pt")
        # 按 val 完整匹配率选最佳，避免后期过拟合时最后一轮反而更差
        if met["text_exact_match"] > best_val:
            best_val = met["text_exact_match"]
            torch.save({"model": model.state_dict(), "t2i": t2i, "epoch": ep},
                       outdir / "best.pt")

    (outdir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    # test 评估
    ck = torch.load(outdir / "last.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    test_ds = FormLineDataset(ann / "test.jsonl", dd, t2i)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                         collate_fn=collate, num_workers=0)
    test_met = evaluate(model, test_dl, i2t, device)
    (outdir / "test_metrics.json").write_text(
        json.dumps(test_met, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TEST", json.dumps(test_met, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
