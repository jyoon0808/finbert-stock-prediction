"""Encode all aligned headlines using pinned ProsusAI/finbert and pool by ticker/day.

Run after preparing data/news.csv.gz. Each date is a decision session.
The frozen transformer encodes each title independently. Identical strings
are encoded once. GPU inference is checked against the original PyTorch model.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import time
import urllib.request

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer


HERE = Path(__file__).resolve().parent
REV = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
SHA256 = "e5897858ff819aad7629b96ce521ae5477952d03634ef5dd30ed2d76357a9f00"
LABELS = ("positive", "negative", "neutral")
CACHE = Path.home() / ".cache" / "finbert-path1"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_dir(cache):
    folder = cache / REV
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "vocab.txt", "special_tokens_map.json",
                 "tokenizer_config.json", "model.safetensors"):
        dest = folder / name
        if not dest.exists():
            url = f"https://huggingface.co/ProsusAI/finbert/resolve/{REV}/{name}?download=true"
            print(f"Downloading {name}", flush=True)
            temp = folder / f"{name}.{os.getpid()}.part"
            with urllib.request.urlopen(url, timeout=120) as src, temp.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)
            if name == "model.safetensors" and file_hash(temp) != SHA256:
                raise ValueError("Downloaded model does not match pinned SHA-256")
            temp.replace(dest)
    if file_hash(folder / "model.safetensors") != SHA256:
        raise ValueError(f"Model checksum mismatch in {folder}")
    return folder


def encode(model, encoded, label_ids):
    # The original classifier uses dropout(pooler_output); eval() disables dropout.
    with torch.inference_mode():
        output = model.bert(**encoded)
        scores = torch.softmax(model.classifier(output.pooler_output), dim=1)
        return output.last_hidden_state[:, 0, :].contiguous().numpy(), scores[:, label_ids].numpy()


class ExportHeads(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        result = self.model.bert(input_ids=input_ids, attention_mask=attention_mask,
                                 token_type_ids=token_type_ids)
        return result.last_hidden_state[:, 0, :], self.model.classifier(result.pooler_output)


class GPUEncoder:
    def __init__(self, model, model_path, batch_size, label_ids):
        import openvino as ov
        self.core = ov.Core()
        if "GPU" not in self.core.available_devices:
            raise RuntimeError("OpenVINO GPU unavailable. Use --engine torch-cpu for FP32 inference.")
        self.version = ov.__version__
        self.device = self.core.get_property("GPU", "FULL_DEVICE_NAME")
        # The IR is rebuilt from the pinned weights if this encoder changes.
        self.path = model_path / f"heads-{ov.__version__.split('-')[0]}-{file_hash(Path(__file__))[:12]}.xml"
        if not self.path.exists():
            word_ids = torch.tensor([[101, 2080, 102, 0], [101, 102, 0, 0]])
            example = (word_ids, (word_ids != 0).long(), torch.zeros_like(word_ids))
            ir = ov.convert_model(ExportHeads(model).eval(), example_input=example)
            ov.save_model(ir, self.path, compress_to_fp16=False)
        self.batch_size = batch_size
        self.label_ids = label_ids
        self.models = {}

    def __call__(self, encoded):
        n, length = encoded["input_ids"].shape
        if length not in self.models:
            ir = self.core.read_model(self.path)
            ir.reshape({port: [self.batch_size, length] for port in ir.inputs})
            self.models[length] = self.core.compile_model(ir, "GPU", {"INFERENCE_PRECISION_HINT": "f16"})
        inputs = []
        for key in ("input_ids", "attention_mask", "token_type_ids"):
            values = encoded[key].numpy()
            # Repeat a valid sentence for unused slots in the static GPU shape.
            inputs.append(np.concatenate([values, np.repeat(values[:1], self.batch_size - n, axis=0)]))
        outputs = self.models[length](inputs)
        dense, logits = list(outputs.values())
        logits = logits[:n, self.label_ids].astype(np.float32)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return dense[:n].astype(np.float32), exp / exp.sum(axis=1, keepdims=True)


def batches(ids, titles, tok, args):
    # These fixed shape buckets reduce GPU padding. No sample shares information
    # with another inside an eval-mode BERT forward pass.
    lengths = tok([titles[i] for i in ids], truncation=True,
                  max_length=args.max_length, return_length=True)["length"]
    bucket_sizes = sorted({min(width, args.max_length) for width in (16, 32, args.max_length)})
    for width in bucket_sizes:
        subset = [i for i, size in zip(ids, lengths) if width == next(w for w in bucket_sizes if size <= w)]
        for pos in range(0, len(subset), args.batch_size):
            batch = subset[pos:pos + args.batch_size]
            encoded = tok([titles[i] for i in batch], padding="max_length", truncation=True,
                          max_length=width, return_tensors="pt")
            yield batch, encoded


def audit(float_model, fast, tok, titles, args, label_ids):
    # Use only the earliest titles to audit numerical precision.
    cosines, score_deltas, matches = [], [], []
    for _, encoded in batches(range(min(128, len(titles))), titles, tok, args):
        a, p = encode(float_model, encoded, label_ids)
        b, q = fast(encoded)
        cosines.extend(np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)))
        score_deltas.extend(np.abs(p - q).mean(axis=1))
        matches.extend(p.argmax(axis=1) == q.argmax(axis=1))
    return {
        "reference": "float32, identical headline batches",
        "titles": len(matches), "mean_cls_cosine": float(np.mean(cosines)),
        "minimum_cls_cosine": float(np.min(cosines)),
        "mean_absolute_sentiment_probability_difference": float(np.mean(score_deltas)),
        "sentiment_argmax_agreement": float(np.mean(matches)),
    }


def save_npz(path, **arrays):
    temp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def run(args):
    if min(args.threads, args.batch_size) <= 0 or not 2 <= args.max_length <= 512:
        raise ValueError("Invalid batch size, thread count or maximum length")
    torch.set_num_threads(args.threads)
    folder = model_dir(args.cache)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True,
                                                               attn_implementation="eager").eval()
    label_ids = [model.config.label2id[name] for name in LABELS]
    news = pd.read_csv(args.news, usecols=["date", "ticker", "title"], dtype=str,
                       keep_default_na=False).sort_values(["date", "title", "ticker"]).reset_index(drop=True)
    if news.empty or news.eq("").any().any():
        raise ValueError("Missing title, ticker or decision date")
    if not news.date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Decision date must be ISO YYYY-MM-DD")
    codes, titles = pd.factorize(news.title, sort=False)
    first_dates = news.drop_duplicates("title").date.reset_index(drop=True)
    config = dict(model="ProsusAI/finbert", revision=REV, weights_sha256=SHA256,
                  pooling="last_hidden_state[:, 0, :] arithmetic mean across headlines",
                  encoding="all titles, identical text reused at first decision date",
                  engine=args.engine, threads=args.threads, batch_size=args.batch_size,
                  max_length=args.max_length, torch=str(torch.__version__),
                  transformers=transformers.__version__, tokenizer="AutoTokenizer (fast)",
                  platform=platform.machine(), cpu_capability=torch.backends.cpu.get_cpu_capability(),
                  input_sha256=file_hash(args.news),
                  script_sha256=file_hash(Path(__file__)), sentiment_columns=LABELS)
    drift = None
    if args.engine == "openvino-gpu":
        infer = GPUEncoder(model, folder, args.batch_size, label_ids)
        config.update(openvino=infer.version, device=infer.device, precision="FP16 GPU")
        drift = audit(model, infer, tok, titles, args, label_ids)
        print("GPU versus PyTorch FP32:", drift, flush=True)
        if drift["mean_cls_cosine"] < .995 or drift["mean_absolute_sentiment_probability_difference"] > .005:
            raise ValueError("GPU precision audit failed. Use --engine torch-cpu.")
    else:
        config.update(device="CPU", precision="FP32")
        def infer(encoded):
            return encode(model, encoded, label_ids)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    batches_dir = args.cache / "encoded" / fingerprint
    batches_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(news):,} ticker-headline rows; {len(titles):,} distinct headlines", flush=True)
    dense = np.empty((len(titles), model.config.hidden_size), dtype=np.float32)
    scores = np.empty((len(titles), len(LABELS)), dtype=np.float32)
    started = time.monotonic()
    work_count = 0
    for month, dates in first_dates.groupby(first_dates.str[:7], sort=True):
        cache_file = batches_dir / f"{month}.npz"
        ids = dates.index.to_numpy()
        if cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as done:
                dense[ids] = done["embedding"]
                scores[ids] = done["sentiment"]
            continue
        for batch, encoded in batches(ids, titles, tok, args):
            dense[batch], scores[batch] = infer(encoded)
        save_npz(cache_file, embedding=dense[ids], sentiment=scores[ids])
        work_count += len(ids)
        elapsed = time.monotonic() - started
        print(f"{month}  {int(ids[-1])+1:,}/{len(titles):,}  {work_count/elapsed:.1f} titles/s", flush=True)

    keys = pd.MultiIndex.from_frame(news[["ticker", "date"]])
    groups, unique = keys.factorize(sort=True)
    counts = np.bincount(groups)
    em = np.zeros((len(unique), dense.shape[1]), np.float32)
    sm = np.zeros((len(unique), len(LABELS)), np.float32)
    for start in range(0, len(news), 2048):
        rows = slice(start, start + 2048)
        np.add.at(em, groups[rows], dense[codes[rows]])
        np.add.at(sm, groups[rows], scores[codes[rows]])
    em /= counts[:, None]
    sm /= counts[:, None]
    if not np.isfinite(em).all() or not np.allclose(sm.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Invalid pooled FinBERT features")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_npz(args.output, ticker=unique.get_level_values(0).to_numpy(dtype=str),
             date=unique.get_level_values(1).to_numpy(dtype=str),
             embedding=em, sentiment=sm, n_articles=counts)
    config.update(headline_rows=len(news), distinct_headlines=len(titles), stock_days=len(unique),
                  first_date=str(first_dates.min()), last_date=str(first_dates.max()),
                  float32_reference_audit=drift, output_sha256=file_hash(args.output))
    args.output.with_suffix(".json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saved {len(unique):,} covered ticker-days to {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--news", type=Path, default=HERE / "data" / "news.csv.gz")
    parser.add_argument("--output", type=Path, default=HERE / "data" / "finbert_daily.npz")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--engine", choices=["openvino-gpu", "torch-cpu"], default="openvino-gpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--threads", type=int, default=3)
    run(parser.parse_args())
