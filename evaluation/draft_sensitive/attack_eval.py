import os
from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve

from core.classifiers.loader import Loader
from core.classifiers.utils import ModelTrainer, split_data
from core.classifiers.visualization import calculate_metrics
from evaluation.draft_sensitive.feature_modes import apply_feature_mode


PREDICTION_ERROR = "attack method {method} did not return prediction scores and labels"


@dataclass
class AttackTrainingConfig:
    max_epochs: int = 25
    learning_rate: float = 0.0002
    patience: int = 5
    batch_size: int = 32
    test_size: float = 0.2
    valid_size: float = 0.05
    seed: int = 42


def _unpack_prediction_result(result, method: str):
    if result is None:
        raise RuntimeError(PREDICTION_ERROR.format(method=method))

    try:
        scores, labels, _ = result
    except (TypeError, ValueError) as exc:
        raise RuntimeError(PREDICTION_ERROR.format(method=method)) from exc

    if scores is None or labels is None:
        raise RuntimeError(PREDICTION_ERROR.format(method=method))

    return scores, labels


def _best_epoch_or_iteration(history, model):
    best_epoch = history.get("best_epoch", 0) if history else 0
    if best_epoch:
        return best_epoch

    lgbm_model = getattr(model, "model", None)
    best_iteration = getattr(lgbm_model, "best_iteration_", 0)
    return best_iteration or best_epoch


def create_attack_model(method: str, norm: Dict, df_train, seed: int = 42):
    if method == "LightGBM":
        from core.classifiers.lightgbm_classifier import LightGBMClassifier

        return LightGBMClassifier(
            norm=norm,
            n_estimators=1000,
            learning_rate=0.05,
            seed=seed,
        )
    if method == "LSTM":
        from core.classifiers.attention_bi_lstm_classifier import AttentionBiLSTMClassifier

        return AttentionBiLSTMClassifier(norm=norm)
    if method == "CNN":
        from core.classifiers.cnn_classifier import CNNClassifier

        class _CNNLogitsClassifier(CNNClassifier):
            def __init__(self, normalization_params, kernel_width):
                super().__init__(
                    normalization_params=normalization_params,
                    kernel_width=kernel_width,
                )
                self.class_name = "CNNClassifier"

            def forward(self, x):
                probabilities = super().forward(x)
                eps = torch.finfo(probabilities.dtype).eps
                return torch.logit(probabilities.clamp(min=eps, max=1 - eps))

        return _CNNLogitsClassifier(normalization_params=norm, kernel_width=3)
    if method == "BERT":
        from core.classifiers.bert_time_series_classifier import BERTTimeSeriesClassifier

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

    model = create_attack_model(method, norm, df_train, seed=config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = ModelTrainer(model, config, device)

    history = trainer.fit(
        train_dataset,
        val_dataset,
        save_path=os.path.join(output_dir, "model.pth"),
        batch_size=config.batch_size,
    )

    prediction_result = trainer.predict(test_dataset, batch_size=config.batch_size)
    scores, labels = _unpack_prediction_result(prediction_result, method)

    scores = np.asarray(scores)
    labels = np.asarray(labels)
    predictions = (scores > 0.5).astype(int)

    precision, recall, _ = precision_recall_curve(labels, scores)
    pr_auprc = auc(recall, precision)
    conf_matrix = confusion_matrix(labels, predictions, labels=[0, 1])

    metrics = calculate_metrics(labels, scores, predictions, conf_matrix, df_test)
    metrics["AUPRC"] = pr_auprc
    metrics["Best Epoch/Iter"] = _best_epoch_or_iteration(history, model)
    metrics["Train Size"] = len(df_train)
    metrics["Val Size"] = len(df_val)
    metrics["Test Size"] = len(df_test)

    return metrics


__all__ = [
    "AttackTrainingConfig",
    "create_attack_model",
    "evaluate_attack_method",
]
