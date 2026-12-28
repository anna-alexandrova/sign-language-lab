
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from time import perf_counter

from sklearn.metrics import accuracy_score, f1_score
from tqdm.auto import tqdm

from src.long_training import save_checkpoint


def run_epoch_with_progress(
    model,
    dataloader,
    loss_fn,
    device,
    optimizer=None,
    memory_format=torch.contiguous_format,
    description=None,
    frozen_modules=()
):
    is_training = optimizer is not None

    model.train(is_training)

    # Keep frozen modules in evaluation mode
    if is_training:
        for name in frozen_modules:
            model.get_submodule(name).eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_targets = []
    all_predictions = []

    with tqdm(
        dataloader,
        desc=description or (
            'Training' if is_training else 'Validation'
        ),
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
    resume=False,
    min_delta=0.0,
    frozen_modules=()
):
    # Validate configuration
    if min_delta < 0:
        raise ValueError('min_delta must be non-negative.')

    if patience < 1:
        raise ValueError('patience must be positive.')

    best_checkpoint_path = Path(best_checkpoint_path)
    last_checkpoint_path = Path(last_checkpoint_path)
    history_path = Path(history_path)

    history_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Initialize training state
    start_epoch = 1

    best_val_loss = float('inf')
    patience_reference_loss = float('inf')

    best_epoch = 0
    best_model_state = None

    epochs_without_improvement = 0
    history = []

    # Resume interrupted training
    if resume:

        checkpoint = torch.load(
            last_checkpoint_path,
            map_location='cpu',
            weights_only=True
        )

        if checkpoint['min_delta'] != min_delta:
            raise ValueError('Checkpoint min_delta mismatch.')

        if checkpoint['patience'] != patience:
            raise ValueError('Checkpoint patience mismatch.')

        if tuple(checkpoint['frozen_modules']) != tuple(frozen_modules):
            raise ValueError('Checkpoint frozen_modules mismatch.')

        model.load_state_dict(
            checkpoint['model_state_dict']
        )

        optimizer.load_state_dict(
            checkpoint['optimizer_state_dict']
        )

        start_epoch = checkpoint['epoch'] + 1
        history = checkpoint['history']

        best_val_loss = checkpoint['best_val_loss']
        best_epoch = checkpoint['best_epoch']
        best_model_state = checkpoint['best_model_state']

        patience_reference_loss = checkpoint[
            'patience_reference_loss'
        ]

        epochs_without_improvement = checkpoint[
            'epochs_without_improvement'
        ]

        torch.set_rng_state(
            checkpoint['torch_rng_state']
        )

        generator_state = checkpoint.get(
            'train_generator_state'
        )

        if (
            train_loader.generator is not None
            and generator_state is not None
        ):
            train_loader.generator.set_state(generator_state)

        print(f'Resuming training from epoch {start_epoch}.')
        print(f'Best validation loss: {best_val_loss:.6f}')
        print(
            f'Patience: {epochs_without_improvement}/{patience}\n'
        )

    elif last_checkpoint_path.exists():

        raise FileExistsError(
            'A checkpoint already exists. '
            'Use resume=True or specify a new checkpoint path.'
        )

    # Training loop
    for epoch in range(start_epoch, max_epochs + 1):

        if epochs_without_improvement >= patience:
            break

        epoch_start = perf_counter()

        train_metrics = run_epoch_with_progress(
            model=model,
            dataloader=train_loader,
            loss_fn=loss_fn,
            device=device,
            optimizer=optimizer,
            memory_format=memory_format,
            description=f'Epoch {epoch:02d}/{max_epochs} - Train',
            frozen_modules=frozen_modules
        )

        val_metrics = run_epoch_with_progress(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
            memory_format=memory_format,
            description=f'Epoch {epoch:02d}/{max_epochs} - Validation'
        )

        epoch_time = perf_counter() - epoch_start

        val_loss = float(val_metrics['loss'])

        if not np.isfinite(val_loss):
            raise RuntimeError('Non-finite validation loss.')

        # Criterion 1: best checkpoint selection
        is_best = val_loss < best_val_loss

        if is_best:

            best_val_loss = val_loss
            best_epoch = epoch

            best_model_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

        # Criterion 2: minimum improvement for early stopping
        sufficient_improvement = (
            patience_reference_loss - val_loss > min_delta
        )

        if sufficient_improvement:

            patience_reference_loss = val_loss
            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        # Record epoch metrics
        history.append({
            'epoch': epoch,
            'train_loss': float(train_metrics['loss']),
            'train_accuracy': float(train_metrics['accuracy']),
            'train_macro_f1': float(train_metrics['macro_f1']),
            'val_loss': val_loss,
            'val_accuracy': float(val_metrics['accuracy']),
            'val_macro_f1': float(val_metrics['macro_f1']),
            'epoch_time': epoch_time,
            'is_best': bool(is_best),
            'sufficient_improvement': bool(
                sufficient_improvement
            ),
            'best_val_loss': best_val_loss,
            'patience_reference_loss': patience_reference_loss,
            'patience_counter': epochs_without_improvement
        })

        # Save complete training state
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_model_state': best_model_state,
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch,
            'patience_reference_loss': patience_reference_loss,
            'epochs_without_improvement': epochs_without_improvement,
            'patience': patience,
            'min_delta': min_delta,
            'frozen_modules': tuple(frozen_modules),
            'history': history,
            'torch_rng_state': torch.get_rng_state(),
            'train_generator_state': (
                train_loader.generator.get_state()
                if train_loader.generator is not None
                else None
            )
        }

        save_checkpoint(
            checkpoint,
            last_checkpoint_path
        )

        # Save best model
        if is_best:

            save_checkpoint(
                {
                    'epoch': best_epoch,
                    'best_epoch': best_epoch,
                    'model_state_dict': best_model_state,
                    'val_loss': best_val_loss,
                    'best_val_loss': best_val_loss
                },
                best_checkpoint_path
            )

        # Save training history
        pd.DataFrame(history).to_csv(
            history_path,
            index=False
        )

        # Report epoch results
        message = (
            f'Epoch {epoch:02d}/{max_epochs} | '
            f'Train loss: {train_metrics["loss"]:.4f} | '
            f'Val loss: {val_loss:.4f} | '
            f'Val accuracy: {val_metrics["accuracy"]:.4f} | '
            f'Val macro-F1: {val_metrics["macro_f1"]:.4f} | '
            f'Time: {epoch_time / 60:.2f} min | '
            f'Patience: {epochs_without_improvement}/{patience}'
        )

        if is_best:
            message += ' | New best checkpoint'

        if sufficient_improvement:
            message += ' | Patience reset'

        print(message)

        # Early stopping
        if epochs_without_improvement >= patience:

            print(
                f'Early stopping triggered at epoch {epoch}.'
            )

            break

    # Restore the best model
    if best_model_state is not None:

        model.load_state_dict(best_model_state)
        model.eval()

        save_checkpoint(
            {
                'epoch': best_epoch,
                'best_epoch': best_epoch,
                'model_state_dict': best_model_state,
                'val_loss': best_val_loss,
                'best_val_loss': best_val_loss
            },
            best_checkpoint_path
        )

        print(f'\nBest epoch: {best_epoch}')
        print(f'Best validation loss: {best_val_loss:.6f}')
        print('Best model restored.')

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        history_path,
        index=False
    )

    return history_df
