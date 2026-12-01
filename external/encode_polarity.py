"""Pool the pinned FinBERT probabilities and CLS vectors for date-assigned headlines."""

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers


HERE = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache" / "finbert-path1"
PRIVATE = CACHE / "external_transfer"


def load_encoder(path):
    """Load the same tokenizer, classifier and accelerator as the original study."""
    spec = importlib.util.spec_from_file_location("study_finbert_encoder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(args):
    source = load_encoder(args.encoder)
    news = pd.read_csv(args.news, usecols=["ticker", "date", "title"], dtype=str,
                       keep_default_na=False).sort_values(["date", "title", "ticker"])
    if news.empty or news.apply(lambda col: col.str.strip().eq("").any()).any():
        raise ValueError("The input must contain nonempty ticker, date and title values.")
    if not news.date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Dates must use YYYY-MM-DD.")
    pd.to_datetime(news.date, format="%Y-%m-%d", errors="raise")
    if news.duplicated(["ticker", "date", "title"]).any():
        raise ValueError("Duplicate title in a ticker-session. Apply the study's source deduplication.")
    codes, titles = pd.factorize(news.title, sort=False)
    first_dates = news.drop_duplicates("title").date.reset_index(drop=True)

    torch.set_num_threads(2)
    folder = source.model_dir(args.cache)
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, attn_implementation="eager").eval()
    label_ids = [model.config.label2id[name] for name in source.LABELS]
    settings = argparse.Namespace(batch_size=32, max_length=64)
    if args.engine == "openvino-gpu":
        infer = source.GPUEncoder(model, folder, settings.batch_size, label_ids)
        drift = source.audit(model, infer, tokenizer, titles, settings, label_ids)
        if drift["mean_absolute_sentiment_probability_difference"] > .005 or drift["mean_cls_cosine"] < .995:
            raise ValueError(f"Original GPU-to-CPU precision audit failed: {drift}")
        runtime = dict(engine=args.engine, device=infer.device, precision="FP16", openvino=infer.version)
    else:
        def infer(encoded):
            return source.encode(model, encoded, label_ids)
        drift = None
        runtime = dict(engine=args.engine, device="CPU", precision="FP32")
    scores = np.empty((len(titles), len(label_ids)), dtype=np.float32)
    dense = np.empty((len(titles), model.config.hidden_size), dtype=np.float32)
    for month, subset in first_dates.groupby(first_dates.str[:7], sort=True):
        for batch, encoded in source.batches(subset.index.to_numpy(), titles, tokenizer, settings):
            dense[batch], scores[batch] = infer(encoded)
        print(f"{month} completed ({len(subset)} distinct titles)", flush=True)

    keys = pd.MultiIndex.from_frame(news[["ticker", "date"]])
    groups, unique = keys.factorize(sort=True)
    counts = np.bincount(groups)
    pooled = np.zeros((len(unique), len(label_ids)), dtype=np.float32)
    pooled_dense = np.zeros((len(unique), model.config.hidden_size), dtype=np.float32)
    np.add.at(pooled, groups, scores[codes])
    for start in range(0, len(news), 2048):
        part = slice(start, start + 2048)
        np.add.at(pooled_dense, groups[part], dense[codes[part]])
    pooled /= counts[:, None]
    pooled_dense /= counts[:, None]
    if not np.isfinite(pooled).all() or (pooled < 0).any() or not np.allclose(pooled.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid pooled probabilities.")
    if not np.isfinite(pooled_dense).all():
        raise ValueError("Invalid pooled CLS vectors.")
    for group in np.unique(np.linspace(0, len(unique) - 1, min(20, len(unique)), dtype=int)):
        expected = scores[codes[groups == group]].mean(axis=0, dtype=np.float64)
        np.testing.assert_allclose(pooled[group], expected, rtol=1e-5, atol=1e-7)
        expected_dense = dense[codes[groups == group]].mean(axis=0, dtype=np.float64)
        np.testing.assert_allclose(pooled_dense[group], expected_dense, rtol=1e-5, atol=1e-6)
    shared = dict(ticker=unique.get_level_values(0).to_numpy(dtype=str),
                  date=unique.get_level_values(1).to_numpy(dtype=str), n_articles=counts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dense_path = args.output.with_name("dense.npz")
    if dense_path == args.output:
        raise ValueError("Choose a probability output filename other than dense.npz.")
    source.save_npz(dense_path, **shared, embedding=pooled_dense)
    source.save_npz(args.output, **shared, sentiment=pooled)
    metadata = dict(model="ProsusAI/finbert", revision=source.REV, weights_sha256=source.SHA256,
                    sentiment_columns=source.LABELS, pooling="Arithmetic mean of eligible title probabilities per ticker and decision date",
                    tokenizer="AutoTokenizer (fast)", max_length=settings.max_length, batch_size=settings.batch_size,
                    torch=str(torch.__version__), transformers=transformers.__version__, **runtime,
                    input_sha256=source.file_hash(args.news), output_sha256=source.file_hash(args.output),
                    dense_output_sha256=source.file_hash(dense_path), dense_coordinates=model.config.hidden_size,
                    dense_pooling="Arithmetic mean of final-layer CLS vectors over the same ticker-session associations",
                    encoder_adapter_sha256=source.file_hash(Path(__file__)), original_encoder_sha256=source.file_hash(args.encoder),
                    headline_rows=len(news), distinct_titles=len(titles), covered_stock_days=len(unique),
                    first_date=str(news.date.min()), last_date=str(news.date.max()), tickers=sorted(news.ticker.unique()),
                    float32_reference_audit=drift, independent_mean_checks=min(20, len(unique)))
    args.provenance.parent.mkdir(parents=True, exist_ok=True)
    temp = args.provenance.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.provenance)
    print(f"Saved {len(unique)} ticker-session means from {len(news)} associations.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--news", type=Path, default=PRIVATE / "news.csv.gz")
    parser.add_argument("--output", type=Path, default=PRIVATE / "polarity.npz",
                        help="Polarity NPZ path. Daily CLS vectors are saved beside it as dense.npz.")
    parser.add_argument("--provenance", type=Path, default=HERE / "encoder_provenance.json")
    parser.add_argument("--encoder", type=Path, default=HERE / "sources" / "encode_finbert.py")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--engine", choices=["openvino-gpu", "torch-cpu"], default="openvino-gpu")
    run(parser.parse_args())
