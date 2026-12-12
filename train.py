import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse, csv, math, random, subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoProcessor, AutoTokenizer, BertModel, Wav2Vec2Model,
                          WhisperForConditionalGeneration,
                          get_cosine_schedule_with_warmup)

AUDIO_MODEL = "facebook/wav2vec2-base-960h"
ASR_MODEL = "openai/whisper-base.en"
TEXT_MODEL = "bert-base-uncased"
SAMPLE_RATE = 16000


def read_items(root, split):
    root = Path(root)
    with open(root / "csvs" / f"{split}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return [{"id": r["filename"], "split": split,
             "path": str(root / "audios" / split / f'{r["filename"]}.wav'),
             "label": float(r["label"]) if r.get("label") not in (None, "") else None}
            for r in rows]


def decode_audio(path, max_sec):
    # Supplied .wav files mix RIFF PCM at several rates with MP4 containers,
    # so decode the original file on request to mono 16 kHz and truncate.
    raw = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", path,
         "-t", f"{max_sec + 0.1:.3f}", "-f", "f32le", "-ac", "1",
         "-ar", str(SAMPLE_RATE), "-"],
        capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.float32).copy()[:int(round(max_sec * SAMPLE_RATE))]
    return np.pad(x, (0, 400 - len(x))) if len(x) < 400 else x  # wav2vec2 minimum


def add_transcripts(items, max_sec, cache):
    # No transcripts were supplied. wav2vec CTC and Whisper tiny/base/small
    # were checked on 5.0 and 1.0 clips; base.en was clearest without removing
    # the low-scoring clip's grammar errors, and small.en gave no gain.
    cache = Path(cache)
    saved = {}
    if cache.exists():
        with open(cache, newline="", encoding="utf-8") as f:
            saved = {(r["split"], r["id"]): r["text"] for r in csv.DictReader(f)}
    missing = [x for x in items if (x["split"], x["id"]) not in saved]
    if missing:
        processor = AutoProcessor.from_pretrained(ASR_MODEL)
        asr = WhisperForConditionalGeneration.from_pretrained(ASR_MODEL).eval()
        for i, item in enumerate(missing, 1):
            x = decode_audio(item["path"], max_sec)
            parts = []
            for start in range(0, len(x), 30 * SAMPLE_RATE):  # Whisper window
                inputs = processor(x[start:start + 30 * SAMPLE_RATE],
                                   sampling_rate=SAMPLE_RATE, return_tensors="pt")
                with torch.no_grad():
                    ids = asr.generate(inputs.input_features, max_new_tokens=192)
                parts.append(processor.batch_decode(
                    ids, skip_special_tokens=True,
                    clean_up_tokenization_spaces=False)[0].strip())
            saved[(item["split"], item["id"])] = " ".join(p for p in parts if p).strip()
            if i % 10 == 0 or i == len(missing):
                print(f"transcribed {i}/{len(missing)}", flush=True)
        with open(cache, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["split", "id", "text"])
            w.writerows([s, i, t] for (s, i), t in saved.items())
    for item in items:
        item["text"] = saved[(item["split"], item["id"])] or "[UNK]"
    return items


class SpeechDataset(Dataset):
    def __init__(self, items, max_sec, train=False):
        self.items, self.max_sec, self.train = items, max_sec, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        x = decode_audio(item["path"], self.max_sec)
        if self.train:
            x = x * np.float32(10.0 ** (np.random.uniform(-6.0, 6.0) / 20.0))
            power = float(np.mean(x ** 2))
            if power > 1e-12:
                snr = np.random.uniform(15.0, 30.0)
                noise = np.random.normal(0.0, math.sqrt(power / 10.0 ** (snr / 10.0)), len(x))
                x = (x + noise).astype(np.float32)
        # No per-clip amplitude normalisation: it would undo the random gain.
        return {"id": item["id"], "audio": torch.from_numpy(x.astype(np.float32, copy=False)),
                "text": item["text"],
                "label": float("nan") if item["label"] is None else item["label"]}


class Collate:
    # Top-level and picklable, so num_workers=2 works on Python 3.14.
    def __init__(self, tokenizer, max_text_len=256):
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len

    def __call__(self, batch):
        lengths = torch.tensor([len(x["audio"]) for x in batch], dtype=torch.long)
        audio = torch.zeros(len(batch), int(lengths.max()))
        mask = torch.zeros(len(batch), int(lengths.max()), dtype=torch.long)
        for i, x in enumerate(batch):
            audio[i, :len(x["audio"])] = x["audio"]
            mask[i, :len(x["audio"])] = 1
        text = self.tokenizer([x["text"] for x in batch], padding=True, truncation=True,
                              max_length=self.max_text_len, return_tensors="pt")
        return {"ids": [x["id"] for x in batch], "audio": audio, "audio_mask": mask,
                "audio_lengths": lengths, "input_ids": text.input_ids,
                "text_mask": text.attention_mask,
                "labels": torch.tensor([x["label"] for x in batch], dtype=torch.float32)}


def make_collate(tokenizer, max_text_len=256):
    return Collate(tokenizer, max_text_len)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed); np.random.seed(seed)


def weighted_layers(hidden_states, weights):
    weights = weights.softmax(dim=0).view(-1, 1, 1, 1)
    return (torch.stack(hidden_states) * weights).sum(dim=0)


def masked_mean(x, mask):
    mask = mask.unsqueeze(-1).to(x.dtype)
    return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


class GrammarModel(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.d = d
        self.audio_encoder = Wav2Vec2Model.from_pretrained(AUDIO_MODEL)
        self.text_encoder = BertModel.from_pretrained(TEXT_MODEL)
        for encoder in (self.audio_encoder, self.text_encoder):
            encoder.eval()
            for p in encoder.parameters():
                p.requires_grad = False

        self.audio_layer_weights = nn.Parameter(torch.zeros(13))  # embedding + 12
        self.text_layer_weights = nn.Parameter(torch.zeros(13))
        self.audio_proj = nn.Linear(768, d)
        self.audio_transformer = nn.TransformerEncoderLayer(
            d, 4, 4 * d, dropout=0.1, batch_first=True)
        self.audio_pool = nn.Linear(d, 1)
        self.text_proj = nn.Linear(768, d)
        self.gru = nn.GRU(d, d // 2, bidirectional=True, batch_first=True)
        self.text_pool_proj = nn.Linear(2 * d, d)
        self.cross_attn = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        self.gate = nn.Linear(3 * d, 3 * d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(d, 1))

    def train(self, mode=True):
        super().train(mode)
        self.audio_encoder.eval(); self.text_encoder.eval()  # frozen means eval too
        return self

    def forward(self, batch):
        with torch.no_grad():
            audio_out = self.audio_encoder(batch["audio"], attention_mask=batch["audio_mask"],
                                           output_hidden_states=True)
            text_out = self.text_encoder(batch["input_ids"], attention_mask=batch["text_mask"],
                                         output_hidden_states=True)

        audio = self.audio_proj(weighted_layers(audio_out.hidden_states,
                                                self.audio_layer_weights))
        lengths = batch["audio_lengths"].clone()
        for kernel, stride in zip(self.audio_encoder.config.conv_kernel,
                                  self.audio_encoder.config.conv_stride):
            lengths = (lengths - kernel) // stride + 1
        frame_mask = torch.arange(audio.size(1))[None, :] < lengths.clamp(max=audio.size(1))[:, None]
        audio = self.audio_transformer(audio, src_key_padding_mask=~frame_mask)
        scores = self.audio_pool(audio).squeeze(-1).masked_fill(~frame_mask, -1e9)
        a = (audio * scores.softmax(dim=1).unsqueeze(-1)).sum(dim=1)

        text = self.text_proj(weighted_layers(text_out.hidden_states,
                                              self.text_layer_weights))
        text_lengths = batch["text_mask"].sum(dim=1).clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            text, text_lengths.cpu(), batch_first=True, enforce_sorted=False)
        text, _ = nn.utils.rnn.pad_packed_sequence(
            self.gru(packed)[0], batch_first=True, total_length=batch["text_mask"].size(1))
        text_mask = batch["text_mask"].bool()
        mean = masked_mean(text, text_mask)
        maximum = text.masked_fill(~text_mask.unsqueeze(-1), -1e9).amax(dim=1)
        t = self.text_pool_proj(torch.cat([mean, maximum], dim=-1))

        crossed, _ = self.cross_attn(text, audio, audio, key_padding_mask=~frame_mask,
                                     need_weights=False)
        c = masked_mean(self.cross_norm(text + crossed), text_mask)

        vectors = torch.stack([a, t, c], dim=1)              # batch, 3, d
        logits = self.gate(torch.cat([a, t, c], dim=-1)).view(len(a), 3, self.d)
        fused = (vectors * logits.softmax(dim=1)).sum(dim=1) # softmax over sources
        return 1 + 4 * torch.sigmoid(self.head(fused).squeeze(-1))  # always 1 to 5


def split_items(items, seed):
    rng = random.Random(seed)
    by_label = {}
    for i, item in enumerate(items):
        by_label.setdefault(item["label"], []).append(i)
    val = set()
    for indices in by_label.values():
        rng.shuffle(indices)
        if len(indices) > 1:
            val.update(indices[:max(1, round(0.2 * len(indices)))])
    return ([x for i, x in enumerate(items) if i not in val],
            [x for i, x in enumerate(items) if i in val])  # original order


def param_groups(model, lr_seq, lr_head):
    norms = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm)
             for p in m.parameters(recurse=False)}
    head_names = ("audio_layer_weights", "text_layer_weights", "gate.", "head.")
    buckets = {k: [] for k in ("seq_decay", "seq_no_decay", "head_decay", "head_no_decay")}
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert id(p) not in seen
        seen.add(id(p))
        no_decay = "bias" in name or id(p) in norms or name.endswith("layer_weights")
        key = ("head_" if name.startswith(head_names) else "seq_") + ("no_decay" if no_decay else "decay")
        buckets[key].append(p)
    assert len(seen) == sum(len(v) for v in buckets.values())
    assert sum(p.numel() for v in buckets.values() for p in v) == \
        sum(p.numel() for p in model.parameters() if p.requires_grad)
    return [{"name": "seq_decay", "params": buckets["seq_decay"], "lr": lr_seq, "weight_decay": 0.01},
            {"name": "seq_no_decay", "params": buckets["seq_no_decay"], "lr": lr_seq, "weight_decay": 0.0},
            {"name": "head_decay", "params": buckets["head_decay"], "lr": lr_head, "weight_decay": 0.01},
            {"name": "head_no_decay", "params": buckets["head_no_decay"], "lr": lr_head, "weight_decay": 0.0}]


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    ids, preds, targets = [], [], []
    for batch in loader:
        ids += batch["ids"]; preds += model(batch).tolist(); targets += batch["labels"].tolist()
    preds, targets = np.array(preds), np.array(targets)
    if np.isnan(targets).any():
        return ids, preds, targets, float("nan"), float("nan")
    pearson = float(np.corrcoef(preds, targets)[0, 1]) if preds.std() > 1e-12 else 0.0
    return ids, preds, targets, pearson, float(np.sqrt(np.mean((preds - targets) ** 2)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data/dataset")
    p.add_argument("--max_audio_sec", type=float, default=20.0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    # 0.5/0.5: MSE matches RMSE, L1 is robust to half-point rating outliers.
    p.add_argument("--l1_weight", type=float, default=0.5)
    p.add_argument("--mse_weight", type=float, default=0.5)
    # New sequence layers need 1e-4 in a few epochs; scalars/gate/head can use 1e-3.
    p.add_argument("--lr_seq", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--checkpoint", default="checkpoint.pt")
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    items = add_transcripts(read_items(args.data_root, "train"), args.max_audio_sec,
                            f"transcripts_{args.max_audio_sec:g}s.csv")
    train_items, val_items = split_items(items, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(SpeechDataset(train_items, args.max_audio_sec, train=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        collate_fn=make_collate(tokenizer), worker_init_fn=seed_worker, generator=generator)
    val_loader = DataLoader(SpeechDataset(val_items, args.max_audio_sec),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        collate_fn=make_collate(tokenizer), worker_init_fn=seed_worker)
    print(f"CPU train={len(train_items)} val={len(val_items)} workers={args.num_workers}", flush=True)

    model = GrammarModel()
    print("frozen parameters:", sum(p.numel() for p in model.parameters() if not p.requires_grad))
    print("trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    groups = param_groups(model, args.lr_seq, args.lr_head)
    for i, g in enumerate(groups, 1):
        print(f"group {i} {g['name']}: lr={g['lr']} weight_decay={g['weight_decay']} "
              f"params={sum(p.numel() for p in g['params'])}")
    optimizer = torch.optim.AdamW([{k: g[k] for k in ("params", "lr", "weight_decay")} for g in groups])
    steps = args.epochs * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, round(0.1 * steps)), steps)
    best_rmse = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = np.zeros(3); seen = 0; norms = []
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            preds = model(batch)
            l1 = F.l1_loss(preds, batch["labels"]); mse = F.mse_loss(preds, batch["labels"])
            loss = args.l1_weight * l1 + args.mse_weight * mse
            loss.backward()
            norms.append(math.sqrt(sum(float(p.grad.norm()) ** 2 for p in model.parameters()
                                       if p.grad is not None)))
            optimizer.step(); scheduler.step()  # once per optimizer step
            totals += np.array([loss.item(), l1.item(), mse.item()]) * len(preds); seen += len(preds)
            print(f"epoch {epoch} step {step}/{len(train_loader)} total={loss.item():.4f} "
                  f"L1={l1.item():.4f} MSE={mse.item():.4f} grad_norm={norms[-1]:.4f}", flush=True)
        _, _, _, pearson, rmse = evaluate(model, val_loader)
        print(f"EPOCH {epoch}: total={totals[0]/seen:.4f} L1={totals[1]/seen:.4f} "
              f"MSE={totals[2]/seen:.4f} grad_norm={np.mean(norms):.4f} "
              f"val_Pearson={pearson:.4f} val_RMSE={rmse:.4f}", flush=True)
        if rmse < best_rmse:
            best_rmse = rmse
            trainable = {n for n, p in model.named_parameters() if p.requires_grad}
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()
                                       if k in trainable},
                        "max_audio_sec": args.max_audio_sec, "val_ids": [x["id"] for x in val_items],
                        "val_pearson": pearson, "val_rmse": rmse, "epoch": epoch}, args.checkpoint)
            print("saved best checkpoint:", args.checkpoint, flush=True)


if __name__ == "__main__":
    main()
