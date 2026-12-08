import random
import time
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.stats import spearmanr


def precision_context(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' and torch.cuda.is_bf16_supported() else nullcontext()


def seed_run(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


@torch.inference_mode()
def score_model(model, loader, device, target_mean, target_std):
    model.eval()
    actual, predicted = [], []
    for images, labels in loader:
        with precision_context(device):
            predictions = model(images.to(device, non_blocking=True))
        predicted.append(predictions.float().cpu().numpy().ravel())
        actual.append(labels.numpy().ravel())
    actual = np.concatenate(actual) * target_std + target_mean
    predicted = np.concatenate(predicted) * target_std + target_mean
    if not np.isfinite(predicted).all():
        raise FloatingPointError('Nonfinite predictions')
    errors = predicted - actual
    scores = dict(srocc=float(spearmanr(actual, predicted).statistic) if np.std(predicted) else float('nan'),
                  mae=float(np.abs(errors).mean()), rmse=float(np.sqrt(np.square(errors).mean())))
    return scores, actual, predicted


def fit_quality_model(model, train_loader, validation_loader, device, output_dir,
                      target_mean, target_std, settings):

    output_dir = Path(output_dir)
    if (output_dir.parent / 'test_lock.json').exists():
        raise FileExistsError('Test evaluation is already saved. Rerun the results cells, or use a new output folder for a new experiment.')
    output_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'],
                                  weight_decay=settings['weight_decay'])
    best_key, best, history = (-float('inf'), -float('inf')), None, []
    for epoch in range(1, settings['epochs'] + 1):
        model.train()
        synchronize(device)
        start = time.perf_counter()
        squared_error, count = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with precision_context(device):
                predictions = model(images)
            loss = nn.functional.mse_loss(predictions.float(), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            squared_error += loss.detach().item() * len(images)
            count += len(images)
        synchronize(device)
        training_seconds = time.perf_counter() - start
        val_start = time.perf_counter()
        scores, _, _ = score_model(model, validation_loader, device, target_mean, target_std)
        synchronize(device)
        row = dict(epoch=epoch, train_mse=squared_error / count, training_seconds=training_seconds,
                   validation_seconds=time.perf_counter() - val_start,
                   **{f'val_{k}': v for k, v in scores.items()})
        history.append(row)
        pd.DataFrame(history).to_csv(output_dir / 'history.csv', index=False)

        key = (scores['srocc'] if np.isfinite(scores['srocc']) else -float('inf'), -scores['rmse'])
        if best is None or key > best_key:
            best_key, best = key, row.copy()
            torch.save(dict(model_state=model.state_dict(), settings=settings, best_epoch=epoch,
                            validation=scores, target_mean=target_mean, target_std=target_std),
                       output_dir / 'best.pt')
        print(f"{output_dir.name} {epoch:02d}/{settings['epochs']} | "
              f"val SROCC {scores['srocc']:.4f} | train {training_seconds:.1f}s", flush=True)
    model.load_state_dict(torch.load(output_dir / 'best.pt', map_location=device,
                                     weights_only=True)['model_state'])
    result = dict(settings, parameters=sum(p.numel() for p in model.parameters()),
                  best_epoch=best['epoch'], val_srocc=best['val_srocc'], val_mae=best['val_mae'],
                  val_rmse=best['val_rmse'],
                  train_seconds_per_epoch=float(np.mean([r['training_seconds'] for r in history])),
                  total_training_seconds=float(sum(r['training_seconds'] for r in history)))
    return result, pd.DataFrame(history)


@torch.inference_mode()
def benchmark_inference(model, images, device, warmup=10, repeats=30):

    model.eval().to(device)
    images = images.to(device)
    for _ in range(warmup):
        with precision_context(device):
            model(images)
    synchronize(device)
    times = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        with precision_context(device):
            model(images)
        synchronize(device)
        times.append((time.perf_counter() - start) * 1000 / len(images))
    return dict(inference_ms_per_image=float(np.median(times)),
                inference_iqr_ms=float(np.percentile(times, 75) - np.percentile(times, 25)),
                inference_batch_size=len(images))
