"""Train the RECALL multi-label topic classifier.

Usage:
    python -m ml.train
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from . import config
from .dataset import (
    TopicDataset,
    label_distribution,
    load_examples,
    save_splits,
    split_examples,
)


def tune_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, float]:
    """Select one global threshold on validation data using micro F1."""
    from sklearn.metrics import f1_score

    best_threshold = config.THRESHOLD
    best_score = -1.0

    for threshold in np.arange(0.05, 0.96, 0.05):
        predictions = (probabilities >= threshold).astype(int)

        score = f1_score(
            y_true,
            predictions,
            average="micro",
            zero_division=0,
        )

        if score > best_score:
            best_threshold = float(threshold)
            best_score = float(score)

    return best_threshold, best_score


def tune_per_class_thresholds(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    labels: list[str],
    fallback_threshold: float,
) -> dict[str, float]:
    """Select optimal per-class probability threshold on validation data by F1."""
    from sklearn.metrics import f1_score

    thresholds_grid = np.arange(0.05, 0.96, 0.05)
    per_class: dict[str, float] = {}
    for idx, label in enumerate(labels):
        c_true = y_true[:, idx]
        if np.sum(c_true) == 0:
            per_class[label] = round(float(fallback_threshold), 4)
            continue
        c_probs = probabilities[:, idx]
        best_thr = float(fallback_threshold)
        best_f1 = -1.0
        for thr in thresholds_grid:
            preds = (c_probs >= thr).astype(int)
            score = float(f1_score(c_true, preds, zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_thr = float(thr)
        per_class[label] = round(best_thr, 4)
    return per_class


def main() -> None:
    # ---------------------------------------------------------
    # Load ML dependencies
    # ---------------------------------------------------------
    try:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )

    except ImportError as exc:
        raise SystemExit(
            "Training requires transformers and torch. "
            "Install the ML dependencies from backend/requirements.txt, "
            "then rerun `python -m ml.train`."
        ) from exc

    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )

    # ---------------------------------------------------------
    # Dataset
    # ---------------------------------------------------------
    examples = load_examples()
    splits = split_examples(examples)

    save_splits(splits)

    print(f"Dataset: {len(examples)} samples")

    for name, rows in splits.items():
        print(
            f"{name}: {len(rows)} | "
            f"label counts: {label_distribution(rows)}"
        )

    # ---------------------------------------------------------
    # Tokenizer
    # ---------------------------------------------------------
    print(f"\nLoading tokenizer: {config.MODEL_NAME}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            config.MODEL_NAME
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(
            config.MODEL_NAME,
            local_files_only=True,
        )

    # ---------------------------------------------------------
    # Datasets
    # ---------------------------------------------------------
    train_ds = TopicDataset(
        splits["train"],
        tokenizer,
    )

    val_ds = TopicDataset(
        splits["validation"],
        tokenizer,
    )

    test_ds = TopicDataset(
        splits["test"],
        tokenizer,
    )

    # ---------------------------------------------------------
    # Model
    # ---------------------------------------------------------
    print(f"\nLoading model: {config.MODEL_NAME}")

    model_kwargs = dict(
        num_labels=len(config.LABELS),
        problem_type="multi_label_classification",
        id2label={
            str(i): label
            for i, label in enumerate(config.LABELS)
        },
        label2id={
            label: i
            for i, label in enumerate(config.LABELS)
        },
    )
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            config.MODEL_NAME,
            **model_kwargs,
        )
    except OSError:
        model = AutoModelForSequenceClassification.from_pretrained(
            config.MODEL_NAME,
            local_files_only=True,
            **model_kwargs,
        )

    # ---------------------------------------------------------
    # IMPORTANT:
    # Dynamically pad examples within each batch.
    #
    # Without this, examples such as:
    #   [25 tokens]
    #   [22 tokens]
    #
    # cannot be stacked into a single tensor.
    # ---------------------------------------------------------
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer
    )

    # ---------------------------------------------------------
    # Metrics
    # ---------------------------------------------------------
    def metrics(eval_pred):
        logits, labels = eval_pred

        probabilities = 1 / (
            1 + np.exp(-logits)
        )

        predictions = (
            probabilities >= config.THRESHOLD
        ).astype(int)

        return {
            "micro_f1": f1_score(
                labels,
                predictions,
                average="micro",
                zero_division=0,
            ),
            "macro_f1": f1_score(
                labels,
                predictions,
                average="macro",
                zero_division=0,
            ),
            "precision": precision_score(
                labels,
                predictions,
                average="micro",
                zero_division=0,
            ),
            "recall": recall_score(
                labels,
                predictions,
                average="micro",
                zero_division=0,
            ),
            "subset_accuracy": accuracy_score(
                labels,
                predictions,
            ),
        }

    # ---------------------------------------------------------
    # Training configuration
    # ---------------------------------------------------------
    epochs = int(os.getenv("RECALL_CLASSIFIER_EPOCHS", str(config.EPOCHS)))
    output_dir = config.MODEL_DIR / "checkpoints"

    args_kwargs = dict(
        output_dir=str(output_dir),

        learning_rate=config.LEARNING_RATE,

        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,

        num_train_epochs=epochs,

        weight_decay=0.01,

        warmup_ratio=0.1,

        lr_scheduler_type="cosine",

        seed=config.SEED,

        logging_steps=max(
            1,
            len(train_ds)
            // max(1, config.BATCH_SIZE),
        ),

        save_strategy="epoch",

        save_total_limit=1,

        report_to="none",

        load_best_model_at_end=True,

        metric_for_best_model="micro_f1",

        greater_is_better=True,
    )

    # Transformers renamed evaluation_strategy
    # to eval_strategy in newer versions.
    try:
        args = TrainingArguments(
            eval_strategy="epoch",
            **args_kwargs,
        )
    except TypeError:
        args = TrainingArguments(
            evaluation_strategy="epoch",
            **args_kwargs,
        )

    # ---------------------------------------------------------
    # Trainer
    # ---------------------------------------------------------
    pos_weight_val = float(
        os.getenv(
            "RECALL_CLASSIFIER_POS_WEIGHT",
            "5.0" if len(config.LABELS) > 20 else "1.0",
        )
    )
    ce_weight = float(
        os.getenv(
            "RECALL_CLASSIFIER_CE_WEIGHT",
            "1.0" if len(config.LABELS) > 20 else "0.0",
        )
    )

    class WeightedBCETrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            pw = torch.full(
                (logits.size(-1),),
                pos_weight_val,
                dtype=logits.dtype,
                device=logits.device,
            )
            bce_loss = torch.nn.BCEWithLogitsLoss(pos_weight=pw)(logits, labels.float())
            if ce_weight > 0.0:
                single_mask = labels.sum(dim=-1) == 1
                if single_mask.any():
                    targets = labels[single_mask].argmax(dim=-1).long()
                    ce_loss = torch.nn.CrossEntropyLoss(label_smoothing=0.05)(
                        logits[single_mask], targets
                    )
                    loss = bce_loss + ce_weight * ce_loss
                else:
                    loss = bce_loss
            else:
                loss = bce_loss
            return (loss, outputs) if return_outputs else loss

    trainer = WeightedBCETrainer(
        model=model,
        args=args,

        train_dataset=train_ds,
        eval_dataset=val_ds,

        # THIS IS THE IMPORTANT FIX
        data_collator=data_collator,

        compute_metrics=metrics,
    )

    # ---------------------------------------------------------
    # Train
    # ---------------------------------------------------------
    freeze_encoder = os.getenv("RECALL_CLASSIFIER_FREEZE_ENCODER", "false").strip().lower() in ("1", "true", "yes")
    freeze_layers = int(os.getenv("RECALL_CLASSIFIER_FREEZE_LAYERS", "0"))
    head_epochs = int(os.getenv("RECALL_CLASSIFIER_HEAD_EPOCHS", "25"))
    head_lr = float(os.getenv("RECALL_CLASSIFIER_HEAD_LR", "2e-3"))

    if not freeze_encoder and freeze_layers > 0:
        base_enc = model.base_model
        if hasattr(base_enc, "embeddings"):
            for param in base_enc.embeddings.parameters():
                param.requires_grad = False
        encoder_layers = None
        if hasattr(base_enc, "encoder") and hasattr(base_enc.encoder, "layer"):
            encoder_layers = base_enc.encoder.layer
        elif hasattr(base_enc, "transformer") and hasattr(base_enc.transformer, "layer"):
            encoder_layers = base_enc.transformer.layer
        if encoder_layers is not None:
            for layer in list(encoder_layers)[:freeze_layers]:
                for param in layer.parameters():
                    param.requires_grad = False
        print(f"\nPartial encoder freeze: embeddings + first {freeze_layers} transformer layers frozen.", flush=True)

    if freeze_encoder:
        from torch.utils.data import DataLoader, TensorDataset

        print(f"\nFrozen-encoder mode enabled (head_epochs={head_epochs}, head_lr={head_lr}, pos_weight={pos_weight_val})...", flush=True)
        base_enc = model.base_model
        for param in base_enc.parameters():
            param.requires_grad = False
        base_enc.eval()

        def _extract_cls_features(dataset):
            loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=data_collator)
            feats_list = []
            labels_list = []
            with torch.inference_mode():
                for batch in loader:
                    out = base_enc(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                    )
                    if hasattr(model, "pooler") or (hasattr(base_enc, "pooler") and base_enc.pooler is not None):
                        feats = out.pooler_output
                    else:
                        feats = out.last_hidden_state[:, 0]
                    feats_list.append(feats.cpu())
                    labels_list.append(batch["labels"].float().cpu())
            return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)

        print("Extracting encoder features for train/val/test...", flush=True)
        start = time.perf_counter()
        X_train, y_train = _extract_cls_features(train_ds)
        X_val, y_val = _extract_cls_features(val_ds)
        X_test, y_test = _extract_cls_features(test_ds)

        has_pre_cls = hasattr(model, "pre_classifier")
        head_params = (
            list(model.pre_classifier.parameters()) + list(model.classifier.parameters())
            if has_pre_cls
            else list(model.classifier.parameters())
        )
        head_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
        optimizer = torch.optim.AdamW(
            head_params,
            lr=head_lr,
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, head_epochs))
        pw_tensor = torch.full((len(config.LABELS),), pos_weight_val, dtype=torch.float32)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw_tensor)

        def _forward_head(bx, train_mode: bool):
            if has_pre_cls:
                model.pre_classifier.train(train_mode)
                model.dropout.train(train_mode)
                model.classifier.train(train_mode)
                hidden = torch.nn.functional.relu(model.pre_classifier(bx))
                hidden = model.dropout(hidden) if train_mode else hidden
                return model.classifier(hidden)
            model.dropout.train(train_mode)
            model.classifier.train(train_mode)
            feats = model.dropout(bx) if train_mode else bx
            return model.classifier(feats)

        for epoch in range(1, head_epochs + 1):
            total_loss = 0.0
            for bx, by in head_loader:
                optimizer.zero_grad()
                logits = _forward_head(bx, train_mode=True)
                loss = loss_fn(logits, by)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * bx.size(0)
            scheduler.step()
            if epoch == 1 or epoch % 5 == 0 or epoch == head_epochs:
                print(f"  Epoch {epoch}/{head_epochs} - loss: {total_loss / len(X_train):.5f}", flush=True)

        training_seconds = time.perf_counter() - start
        print(f"\nTraining completed in {training_seconds:.2f} seconds.", flush=True)

        model.eval()
        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(config.MODEL_DIR))
        tokenizer.save_pretrained(str(config.MODEL_DIR))

        def _predict_head_probs(X_feats):
            with torch.inference_mode():
                logits = _forward_head(X_feats, train_mode=False)
                return torch.sigmoid(logits).cpu().numpy()

        print("\nTuning classification threshold...", flush=True)
        validation_probs = _predict_head_probs(X_val)
        validation_labels = y_val.numpy()
        tuned_threshold, validation_micro_f1 = tune_threshold(validation_labels, validation_probs)
        print(f"Selected threshold: {tuned_threshold:.2f}")
        print(f"Validation micro F1: {validation_micro_f1:.4f}")

        print("\nEvaluating test set...", flush=True)
        test_probs = _predict_head_probs(X_test)
        test_labels = y_test.numpy()
    else:
        print("\nStarting training...\n")

        start = time.perf_counter()

        trainer.train()

        training_seconds = time.perf_counter() - start

        print(
            f"\nTraining completed in "
            f"{training_seconds:.2f} seconds."
        )

        # ---------------------------------------------------------
        # Save trained model
        # ---------------------------------------------------------
        config.MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        trainer.save_model(
            str(config.MODEL_DIR)
        )

        tokenizer.save_pretrained(
            str(config.MODEL_DIR)
        )

        # ---------------------------------------------------------
        # Tune threshold using validation set
        # ---------------------------------------------------------
        print("\nTuning classification threshold...")

        validation_output = trainer.predict(
            val_ds
        )

        validation_probs = 1 / (
            1 + np.exp(
                -validation_output.predictions
            )
        )

        validation_labels = np.asarray(
            validation_output.label_ids
        )

        tuned_threshold, validation_micro_f1 = (
            tune_threshold(
                validation_labels,
                validation_probs,
            )
        )

        print(
            f"Selected threshold: "
            f"{tuned_threshold:.2f}"
        )

        print(
            f"Validation micro F1: "
            f"{validation_micro_f1:.4f}"
        )

        # ---------------------------------------------------------
        # Test evaluation
        # ---------------------------------------------------------
        print("\nEvaluating test set...")

        test_output = trainer.predict(
            test_ds
        )

        test_probs = 1 / (
            1 + np.exp(
                -test_output.predictions
            )
        )

        test_labels = np.asarray(
            test_output.label_ids
        )

    per_class_thresholds = tune_per_class_thresholds(
        validation_labels,
        validation_probs,
        config.LABELS,
        tuned_threshold,
    )
    col_thresholds = np.array([per_class_thresholds[lab] for lab in config.LABELS])
    test_predictions = (
        test_probs >= col_thresholds
    ).astype(int)

    if output_dir.exists():
        import shutil
        shutil.rmtree(output_dir, ignore_errors=True)

    test_result = {
        "test_micro_f1": float(
            f1_score(
                test_labels,
                test_predictions,
                average="micro",
                zero_division=0,
            )
        ),

        "test_macro_f1": float(
            f1_score(
                test_labels,
                test_predictions,
                average="macro",
                zero_division=0,
            )
        ),

        "test_precision": float(
            precision_score(
                test_labels,
                test_predictions,
                average="micro",
                zero_division=0,
            )
        ),

        "test_recall": float(
            recall_score(
                test_labels,
                test_predictions,
                average="micro",
                zero_division=0,
            )
        ),
    }

    # ---------------------------------------------------------
    # Save metadata
    # ---------------------------------------------------------
    metadata = {
        "model_name": config.MODEL_NAME,

        "labels": config.LABELS,

        "threshold": tuned_threshold,

        "per_class_thresholds": per_class_thresholds,

        "threshold_selection": (
            "per-class and global thresholds selected on validation "
            "set by F1"
        ),

        "validation_micro_f1_at_selected_threshold": (
            validation_micro_f1
        ),

        "max_length": config.MAX_LENGTH,

        "chunk_size": config.CHUNK_SIZE,

        "chunk_overlap": config.CHUNK_OVERLAP,

        "top_k_chunks": config.TOP_K_CHUNKS,

        "learning_rate": config.LEARNING_RATE,

        "batch_size": config.BATCH_SIZE,

        "epochs": head_epochs if freeze_encoder else epochs,

        "freeze_encoder": freeze_encoder,

        "seed": config.SEED,

        "dataset_samples": len(examples),

        "split_sizes": {
            key: len(value)
            for key, value in splits.items()
        },

        "training_seconds": round(
            training_seconds,
            2,
        ),

        "test_metrics": test_result,

        "note": (
            "Starter dataset; expand with real "
            "labeled webpage data before making "
            "strong generalization claims."
        ),
    }

    metadata_path = (
        config.MODEL_DIR
        / "recall_classifier_config.json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ---------------------------------------------------------
    # Final report
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("RECALL TRAINING COMPLETE")
    print("=" * 60)

    print(
        f"\nModel: {config.MODEL_NAME}"
    )

    print(
        f"Training samples: {len(examples)}"
    )

    print(
        f"Train: {len(splits['train'])}"
    )

    print(
        f"Validation: {len(splits['validation'])}"
    )

    print(
        f"Test: {len(splits['test'])}"
    )

    print(
        f"\nSelected threshold: "
        f"{tuned_threshold:.2f}"
    )

    print(
        f"Validation micro F1: "
        f"{validation_micro_f1:.4f}"
    )

    print("\nTest metrics:")

    for key, value in test_result.items():
        print(
            f"  {key}: {value:.4f}"
        )

    print(
        f"\nTraining time: "
        f"{training_seconds:.2f} seconds"
    )

    print(
        f"\nModel saved to:\n"
        f"{config.MODEL_DIR}"
    )

    print(
        f"\nMetadata saved to:\n"
        f"{metadata_path}"
    )

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()