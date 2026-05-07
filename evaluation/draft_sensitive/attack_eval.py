import os
from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve

from core.classifiers.attention_bi_lstm_classifier import AttentionBiLSTMClassifier
from core.classifiers.bert_time_series_classifier import BERTTimeSeriesClassifier
from core.classifiers.cnn_classifier import CNNClassifier
from core.classifiers.lightgbm_classifier import LightGBMClassifier
from core.classifiers.loader import Loader
from core.classifiers.utils import ModelTrainer, split_data
from core.classifiers.visualization import calculate_metrics
from evaluation.draft_sensitive.feature_modes import apply_feature_mode


@dataclass
class AttackTrainingConfig:
    max_epochs: int = 25
    learning_rate: float = 0.0002
    patience: int = 5
    batch_size: int = 32
    test_size: float = 0.2
    valid_size: float = 0.05
    seed: int = 42


def create_attack_model(method: str, norm: Dict, df_train):
    if method == "LightGBM":
        return LightGBMClassifier(norm=norm, n_estimators=1000, learning_rate=0.05)
    if method == "LSTM":
        return AttentionBiLSTMClassifier(norm=norm)
    if method == "CNN":
        return CNNClassifier(normalization_params=norm, kernel_width=3)
    if method == "BERT":
        time_boundaries_norm, len_boundaries_norm = BERTTimeSeriesClassifier.calculate_boundaries(
            df_train,
            num_buckets=50,
            norm=norm,
        )
        return BERTTimeSeriesClassifier(
            norm,
            time_boundaries_norm,
            len_boundaries_norm,
            num_buckets=50,
        )

    raise ValueError(f"unsupported attack method: {method}")


def evaluate_attack_method(
    df,
    method: str,
    feature_mode: str,
    config: AttackTrainingConfig,
    output_dir: str,
) -> Dict:
    os.makedirs(output_dir, exist_ok=True)

    df_feature = apply_feature_mode(df, feature_mode)
    df_train, df_val, df_test = split_data(
        df_feature,
        config.seed,
        test_size=config.test_size,
        valid_size=config.valid_size,
    )

    train_dataset = Loader(df_train.copy())
    val_dataset = Loader(df_val.copy())
    test_dataset = Loader(df_test.copy())

    norm = train_dataset.get_normalization()
    train_dataset.apply_normalization(norm)
    val_dataset.apply_normalization(norm)
    test_dataset.apply_normalization(norm)

    model = create_attack_model(method, norm, df_train)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = ModelTrainer(model, config, device)

    history = trainer.fit(
        train_dataset,
        val_dataset,
        save_path=os.path.join(output_dir, "model.pth"),
        batch_size=config.batch_size,
    )

    scores, labels, _ = trainer.predict(test_dataset, batch_size=config.batch_size)
    if scores is None or labels is None:
        raise RuntimeError(
            f"attack method {method} did not return prediction scores and labels"
        )

    scores = np.asarray(scores)
    labels = np.asarray(labels)
    predictions = (scores > 0.5).astype(int)

    precision, recall, _ = precision_recall_curve(labels, scores)
    pr_auprc = auc(recall, precision)
    conf_matrix = confusion_matrix(labels, predictions, labels=[0, 1])

    metrics = calculate_metrics(labels, scores, predictions, conf_matrix, df_test)
    metrics["AUPRC"] = pr_auprc
    metrics["Best Epoch/Iter"] = history.get("best_epoch", 0) if history else 0
    metrics["Train Size"] = len(df_train)
    metrics["Val Size"] = len(df_val)
    metrics["Test Size"] = len(df_test)

    return metrics


__all__ = [
    "AttackTrainingConfig",
    "create_attack_model",
    "evaluate_attack_method",
]
