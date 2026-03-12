# run_benchmark.py
"""One-sided benchmark: transformer embeddings only (no raw-text features).

For each model in MODEL_REGISTRY and each pooling method in config.POOLING_METHODS,
the pipeline:
  1. Loads frozen pretrained encoder
  2. Extracts H-dim embedding per transcript (mean-pool or CLS)
  3. Trains logistic regression classifier
  4. Evaluates on test set

Results are saved to results/results_one_sided.csv with a `pooling` column
so you can directly compare mean vs CLS across models.

To keep only one pooling method, edit POOLING_METHODS in config.py.
"""

import os
import numpy as np
import pandas as pd
import torch
import joblib
from transformers import AutoTokenizer, AutoModel

import config
from models import MODEL_REGISTRY
from benchlib.data_io import load_text_files_from_folders
from benchlib.labels import make_binary_label
from benchlib.splits import make_participant_splits, attach_splits
from benchlib.feature_extraction import extract_features_batch
from benchlib.classifier import train_classifier, get_impairment_scores
from benchlib.eval_utils import eval_binary


def load_frozen_model(model_id: str, device: str):
    """Load a HuggingFace encoder, freeze it, return (model, tokenizer)."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModel.from_pretrained(model_id)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    model.to(device)
    return model, tokenizer


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Pooling methods: {config.POOLING_METHODS}")

    # ── 1) Load data ──
    df = load_text_files_from_folders(config.DATA_DIR, max_rows=config.MAX_ROWS)
    print(f"\nTranscripts: {len(df)}")

    # ── 2) Labels ──
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    df = make_binary_label(df, src_label_col="label", out_col="y")
    print("Class balance:", df["y"].value_counts().to_dict())

    # ── 3) Split by participant ──
    split_df = make_participant_splits(
        df, participant_col="participant_id", split_col="split",
        train_frac=config.TRAIN_FRAC, val_frac=config.VAL_FRAC,
        test_frac=config.TEST_FRAC, seed=config.SEED,
    )
    df = attach_splits(df, split_df, participant_col="participant_id", split_col="split")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df   = df[df["split"] == "val"].reset_index(drop=True)
    test_df  = df[df["split"] == "test"].reset_index(drop=True)

    y_train = train_df["y"].to_numpy().astype(int)
    y_val   = val_df["y"].to_numpy().astype(int)
    y_test  = test_df["y"].to_numpy().astype(int)

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # ── 4) Benchmark loop ──
    results_rows = []

    for entry in MODEL_REGISTRY:
        model_id = entry["model_id"]
        model_name = entry["model_name"]
        safe_name = model_id.replace("/", "__")

        print("\n" + "=" * 70)
        print(f"MODEL: {model_name}  ({model_id})")
        print("=" * 70)

        model, tokenizer = load_frozen_model(model_id, device)
        hidden_size = model.config.hidden_size

        # ── Inner loop: compare pooling methods for this model ──
        for pooling in config.POOLING_METHODS:
            print(f"\n  Pooling: {pooling.upper()}")
            print(f"  Feature dim: {hidden_size}")

            # a) Extract transformer feature vectors
            print(f"  Extracting features [{pooling}]...")
            X_train = extract_features_batch(
                train_df["text"].tolist(), model, tokenizer, device,
                max_length=config.MAX_LENGTH, overlap=config.OVERLAP_TOKENS,
                pooling=pooling, verbose_every=50,
            )
            X_val = extract_features_batch(
                val_df["text"].tolist(), model, tokenizer, device,
                max_length=config.MAX_LENGTH, overlap=config.OVERLAP_TOKENS,
                pooling=pooling, verbose_every=50,
            )
            X_test = extract_features_batch(
                test_df["text"].tolist(), model, tokenizer, device,
                max_length=config.MAX_LENGTH, overlap=config.OVERLAP_TOKENS,
                pooling=pooling, verbose_every=50,
            )

            # b) Save feature vectors
            if config.SAVE_FEATURES:
                os.makedirs(config.FEATURES_DIR, exist_ok=True)
                for split_name, X in [("train", X_train), ("val", X_val), ("test", X_test)]:
                    path = os.path.join(
                        config.FEATURES_DIR,
                        f"{safe_name}_{pooling}_{split_name}.npy"
                    )
                    np.save(path, X)
                print(f"  Saved feature vectors to {config.FEATURES_DIR}/")

            # c) Train classifier
            clf = train_classifier(X_train, y_train, method=config.CLASSIFIER, seed=config.SEED)

            # d) Evaluate
            val_metrics  = eval_binary(clf, X_val, y_val)
            test_metrics = eval_binary(clf, X_test, y_test)

            print(f"  [VAL]  acc={val_metrics['accuracy']:.4f}  f1={val_metrics['f1']:.4f}  auc={val_metrics['auc']:.4f}")
            print(f"  [TEST] acc={test_metrics['accuracy']:.4f}  f1={test_metrics['f1']:.4f}  auc={test_metrics['auc']:.4f}")

            # e) Save trained classifier
            os.makedirs(os.path.join(config.OUTPUT_DIR, "classifiers"), exist_ok=True)
            clf_path = os.path.join(
                config.OUTPUT_DIR, "classifiers",
                f"{safe_name}_{pooling}_classifier.joblib"
            )
            joblib.dump(clf, clf_path)
            print(f"  Saved classifier to {clf_path}")

            # f) Save predictions and scores for plotting
            scores_train = get_impairment_scores(clf, X_train)
            scores_val   = get_impairment_scores(clf, X_val)
            scores_test  = get_impairment_scores(clf, X_test)

            os.makedirs(os.path.join(config.OUTPUT_DIR, "predictions"), exist_ok=True)
            predictions = {
                "y_train_true": y_train,
                "y_val_true":   y_val,
                "y_test_true":  y_test,
                "y_train_pred": clf.predict(X_train),
                "y_val_pred":   clf.predict(X_val),
                "y_test_pred":  clf.predict(X_test),
                "scores_train": scores_train,
                "scores_val":   scores_val,
                "scores_test":  scores_test,
            }
            pred_path = os.path.join(
                config.OUTPUT_DIR, "predictions",
                f"{safe_name}_{pooling}_predictions.npz"
            )
            np.savez(pred_path, **predictions)
            print(f"  Saved predictions to {pred_path}")

            results_rows.append({
                "model_id":        model_id,
                "model_name":      model_name,
                "pooling":         pooling,
                "feature_dim":     hidden_size,
                "max_length":      config.MAX_LENGTH,
                "overlap_tokens":  config.OVERLAP_TOKENS,
                "classifier":      config.CLASSIFIER,
                "val_accuracy":    val_metrics["accuracy"],
                "val_f1":          val_metrics["f1"],
                "val_auc":         val_metrics["auc"],
                "test_accuracy":   test_metrics["accuracy"],
                "test_f1":         test_metrics["f1"],
                "test_auc":        test_metrics["auc"],
            })

        # Free GPU memory after all pooling methods for this model
        del model
        torch.cuda.empty_cache()

    # ── 5) Save results ──
    results_df = pd.DataFrame(results_rows)
    results_path = os.path.join(config.OUTPUT_DIR, "results_one_sided.csv")
    results_df.to_csv(results_path, index=False)
    print(f"\nSaved: {results_path}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
