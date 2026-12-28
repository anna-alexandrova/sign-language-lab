
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import accuracy_score, f1_score


def evaluate_model(model, dataloader, loss_fn, device):

    model.eval()

    total_loss = 0.0
    targets = []
    probabilities = []

    with torch.inference_mode():

        for images, labels in dataloader:

            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = loss_fn(logits, labels)

            total_loss += loss.item() * labels.size(0)

            targets.append(labels.cpu().numpy())
            probabilities.append(
                torch.softmax(logits, dim=1).cpu().numpy()
            )

    targets = np.concatenate(targets)
    probabilities = np.concatenate(probabilities)

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    return {
        'loss': total_loss / len(targets),
        'accuracy': accuracy_score(targets, predictions),
        'macro_f1': f1_score(
            targets,
            predictions,
            average='macro',
            labels=np.arange(probabilities.shape[1]),
            zero_division=0
        ),
        'targets': targets,
        'predictions': predictions,
        'probabilities': probabilities,
        'confidence': confidence
    }


def compute_calibration(targets, probabilities, n_bins=10):

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predictions == targets

    calibration_df = pd.DataFrame({
        'confidence': confidence,
        'correct': correct
    })

    calibration_df['confidence_bin'] = pd.cut(
        confidence,
        bins=np.linspace(0, 1, n_bins + 1),
        include_lowest=True
    )

    calibration_table = calibration_df.groupby(
        'confidence_bin',
        observed=True
    ).agg(
        samples=('correct', 'size'),
        mean_confidence=('confidence', 'mean'),
        accuracy=('correct', 'mean')
    )

    calibration_table['calibration_gap'] = (
        calibration_table['mean_confidence']
        - calibration_table['accuracy']
    )

    calibration_table['weight'] = (
        calibration_table['samples'] / len(targets)
    )

    ece = (
        calibration_table['calibration_gap'].abs()
        * calibration_table['weight']
    ).sum()

    one_hot_targets = np.eye(
        probabilities.shape[1]
    )[targets]

    brier_score = np.mean(
        np.sum((probabilities - one_hot_targets) ** 2, axis=1)
    )

    return {
        'mean_confidence': confidence.mean(),
        'accuracy': correct.mean(),
        'confidence_gap': confidence.mean() - correct.mean(),
        'ece': ece,
        'brier_score': brier_score,
        'calibration_table': calibration_table
    }


def make_predictions_dataframe(targets, probabilities):

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    return pd.DataFrame({
        'test_idx': np.arange(len(targets)),
        'true_label': targets,
        'predicted_label': predictions,
        'confidence': confidence,
        'true_class_probability': probabilities[
            np.arange(len(targets)), targets
        ],
        'correct': predictions == targets
    })
