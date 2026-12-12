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
    p.add_argument("--checkpoint", default="checkpoint.pt")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    max_sec = ckpt["max_audio_sec"]
    model = GrammarModel()
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    trainable = {n for n, x in model.named_parameters() if x.requires_grad}
    assert not trainable.intersection(missing) and not unexpected
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)

    def loader(items):
        items = add_transcripts(items, max_sec, f"transcripts_{max_sec:g}s.csv")
        return DataLoader(SpeechDataset(items, max_sec, train=False),
                          batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, collate_fn=make_collate(tokenizer),
                          worker_init_fn=seed_worker)

    # test.csv has no labels, so the same Pearson/RMSE metrics are reported on
    # the exact held-out validation ids saved in the checkpoint.
    val_ids = set(ckpt["val_ids"])
    val_items = [x for x in read_items(args.data_root, "train") if x["id"] in val_ids]
    _, _, _, pearson, rmse = evaluate(model, loader(val_items))
    print(f"validation Pearson={pearson:.4f} RMSE={rmse:.4f} n={len(val_items)}", flush=True)

    test_items = read_items(args.data_root, "test")
    ids, preds, targets, _, _ = evaluate(model, loader(test_items))
    assert ids == [x["id"] for x in test_items]  # original file order
    assert (preds >= 1.0).all() and (preds <= 5.0).all()
    with open("preds.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["sample_id", "true_score", "predicted_score"])
        for sample_id, true, pred in zip(ids, targets, preds):
            w.writerow([sample_id, "" if np.isnan(true) else true, f"{pred:.6f}"])
    print(f"wrote preds.csv n={len(ids)} range={preds.min():.4f}-{preds.max():.4f}")


if __name__ == "__main__":
    main()
