
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from time import perf_counter

from sklearn.metrics import accuracy_score, f1_score
from tqdm.auto import tqdm


def run_epoch_with_progress(
    model,
    dataloader,
    loss_fn,
    device,
    optimizer=None,
    memory_format=torch.contiguous_format,
    description=None
):
    is_training = optimizer is not None

    model.train(is_training)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_targets = []
    all_predictions = []

    with tqdm(
        dataloader,
        desc=description or ('Training' if is_training else 'Validation'),
        leave=False,
        mininterval=2,
        dynamic_ncols=True
    ) as progress:

        for images, targets in progress:

            images = images.to(
                device=device,
                memory_format=memory_format
            )

            targets = targets.to(device)

            with torch.set_grad_enabled(is_training):

                if is_training:
                    optimizer.zero_grad(set_to_none=True)

                logits = model(images)
                loss = loss_fn(logits, targets)

                if is_training:
                    loss.backward()
                    optimizer.step()

            predictions = logits.detach().argmax(dim=1)

            total_loss += loss.item() * targets.size(0)
            total_correct += (predictions == targets).sum().item()
            total_samples += targets.size(0)

            all_targets.append(targets.cpu().numpy())
            all_predictions.append(predictions.cpu().numpy())

            progress.set_postfix(
                loss=f'{total_loss / total_samples:.4f}',
                acc=f'{total_correct / total_samples:.4f}',
                refresh=False
            )

    all_targets = np.concatenate(all_targets)
    all_predictions = np.concatenate(all_predictions)

    return {
        'loss': total_loss / total_samples,
        'accuracy': accuracy_score(
            all_targets,
            all_predictions
        ),
        'macro_f1': f1_score(
            all_targets,
            all_predictions,
            average='macro',
            zero_division=0
        )
    }


def save_checkpoint(state, path):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + '.tmp')

    torch.save(state, temporary_path)

    temporary_path.replace(path)


def fit_model_with_checkpoints(
    model,
    train_loader,
    val_loader,
    optimizer,
    loss_fn,
    device,
    max_epochs,
    patience,
    best_checkpoint_path,
    last_checkpoint_path,
    history_path,
    memory_format=torch.contiguous_format,
    resume=False
):
    best_checkpoint_path = Path(best_checkpoint_path)
    last_checkpoint_path = Path(last_checkpoint_path)
    history_path = Path(history_path)

    history_path.parent.mkdir(parents=True, exist_ok=True)

    history = []

    start_epoch = 1
    best_val_loss = float('inf')
    best_epoch = 0
    best_model_state = None
    epochs_without_improvement = 0

    # Restore training state
    if resume:

        checkpoint = torch.load(
            last_checkpoint_path,
            map_location='cpu',
            weights_only=True
        )

        model.load_state_dict(
            checkpoint['model_state_dict']
        )

        optimizer.load_state_dict(
            checkpoint['optimizer_state_dict']
        )

        history = checkpoint['history']

        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['best_val_loss']
        best_epoch = checkpoint['best_epoch']
        best_model_state = checkpoint['best_model_state']

        epochs_without_improvement = checkpoint[
            'epochs_without_improvement'
        ]

        torch.set_rng_state(
            checkpoint['torch_rng_state']
        )

        if (
            train_loader.generator is not None
            and checkpoint['train_generator_state'] is not None
        ):
            train_loader.generator.set_state(
                checkpoint['train_generator_state']
            )

        pd.DataFrame(history).to_csv(
            history_path,
            index=False
        )

        save_checkpoint(
            best_model_state,
            best_checkpoint_path
        )

        print(f'Resuming from epoch {start_epoch}')
        print(f'Best validation loss: {best_val_loss:.4f}')

    elif last_checkpoint_path.exists():

        raise FileExistsError(
            'A previous checkpoint exists. '
            'Use resume=True to continue training, '
            'or specify a new checkpoint path.'
        )

    # Training loop
    for epoch in range(start_epoch, max_epochs + 1):

        if epochs_without_improvement >= patience:
            break

        epoch_start = perf_counter()

        train_metrics = run_epoch_with_progress(
            model,
            train_loader,
            loss_fn,
            device,
            optimizer=optimizer,
            memory_format=memory_format,
            description=f'Epoch {epoch:02d}/{max_epochs} | Train'
        )

        val_metrics = run_epoch_with_progress(
            model,
            val_loader,
            loss_fn,
            device,
            memory_format=memory_format,
            description=f'Epoch {epoch:02d}/{max_epochs} | Val'
        )

        epoch_time = perf_counter() - epoch_start

        # Check numerical stability
        if not np.isfinite(val_metrics['loss']):

            raise FloatingPointError(
                f'Non-finite validation loss at epoch {epoch}.'
            )

        # Model selection
        improved = bool(
            val_metrics['loss'] < best_val_loss
        )

        if improved:

            best_val_loss = float(val_metrics['loss'])
            best_epoch = epoch

            epochs_without_improvement = 0

            best_model_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

        else:

            epochs_without_improvement += 1

        # Record epoch metrics
        epoch_record = {
            'epoch': epoch,
            'train_loss': float(train_metrics['loss']),
            'train_accuracy': float(train_metrics['accuracy']),
            'train_macro_f1': float(train_metrics['macro_f1']),
            'val_loss': float(val_metrics['loss']),
            'val_accuracy': float(val_metrics['accuracy']),
            'val_macro_f1': float(val_metrics['macro_f1']),
            'epoch_time': epoch_time,
            'is_best': improved
        }

        history.append(epoch_record)

        # Save complete training state
        save_checkpoint(
            {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_model_state': best_model_state,
                'best_val_loss': best_val_loss,
                'best_epoch': best_epoch,
                'epochs_without_improvement': (
                    epochs_without_improvement
                ),
                'history': history,
                'torch_rng_state': torch.get_rng_state(),
                'train_generator_state': (
                    train_loader.generator.get_state()
                    if train_loader.generator is not None
                    else None
                )
            },
            last_checkpoint_path
        )

        # Save best model
        if improved:

            save_checkpoint(
                best_model_state,
                best_checkpoint_path
            )

        # Export training history
        pd.DataFrame(history).to_csv(
            history_path,
            index=False
        )

        # Report epoch results
        status = (
            ' | New best checkpoint'
            if improved
            else ''
        )

        print(
            f'Epoch {epoch:02d}/{max_epochs} | '
            f'Train loss: {train_metrics["loss"]:.4f} | '
            f'Val loss: {val_metrics["loss"]:.4f} | '
            f'Val accuracy: {val_metrics["accuracy"]:.4f} | '
            f'Val macro-F1: {val_metrics["macro_f1"]:.4f} | '
            f'Time: {epoch_time / 60:.2f} min'
            f'{status}',
            flush=True
        )

        # Early stopping
        if epochs_without_improvement >= patience:

            print(
                f'Early stopping triggered at epoch {epoch}.'
            )

            break

    # Restore selected model
    if best_model_state is not None:

        model.load_state_dict(best_model_state)

        save_checkpoint(
            best_model_state,
            best_checkpoint_path
        )

    print(f'\nBest epoch: {best_epoch}')
    print(f'Best validation loss: {best_val_loss:.4f}')
    print('Best model restored.')

    return pd.DataFrame(history)
