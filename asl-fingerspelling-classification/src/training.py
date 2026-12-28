
import numpy as np
import torch

from sklearn.metrics import accuracy_score, f1_score


def run_epoch(model, dataloader, loss_fn, device, optimizer=None):

    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    total_samples = 0

    all_predictions = []
    all_targets = []

    for inputs, targets in dataloader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):

            outputs = model(inputs)
            loss = loss_fn(outputs, targets)

            if is_training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * targets.size(0)
        total_samples += targets.size(0)

        predictions = outputs.detach().argmax(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())

    return {
        'loss': total_loss / total_samples,
        'accuracy': accuracy_score(all_targets, all_predictions),
        'macro_f1': f1_score(
            all_targets,
            all_predictions,
            average='macro',
            zero_division=0
        )
    }

from time import perf_counter


def fit_model(
    model,
    train_loader,
    val_loader,
    loss_fn,
    optimizer,
    device,
    epochs,
    checkpoint_path
):

    history = []
    best_val_loss = float('inf')

    for epoch in range(1, epochs + 1):

        start_time = perf_counter()

        train_stats = run_epoch(
            model, train_loader, loss_fn, device, optimizer
        )

        val_stats = run_epoch(
            model, val_loader, loss_fn, device
        )

        epoch_time = perf_counter() - start_time

        history.append({
            'epoch': epoch,
            'train_loss': train_stats['loss'],
            'val_loss': val_stats['loss'],
            'train_accuracy': train_stats['accuracy'],
            'val_accuracy': val_stats['accuracy'],
            'train_macro_f1': train_stats['macro_f1'],
            'val_macro_f1': val_stats['macro_f1'],
            'epoch_time': epoch_time
        })

        if val_stats['loss'] < best_val_loss:
            best_val_loss = val_stats['loss']
            torch.save(model.state_dict(), checkpoint_path)

        print(
            f'Epoch {epoch:02d}/{epochs:02d} | '
            f'Train loss: {train_stats["loss"]:.4f} | '
            f'Val loss: {val_stats["loss"]:.4f} | '
            f'Val accuracy: {val_stats["accuracy"]:.4f} | '
            f'Val macro-F1: {val_stats["macro_f1"]:.4f} | '
            f'Time: {epoch_time:.1f}s',
            flush=True
        )

    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )

    return history
