"""
utils.py
Shared training infrastructure for all three models.

Contains:
- get_model(): model factory
- count_parameters(), measure_inference_latency(): efficiency metrics
- train_one_epoch(), validate(): training/eval loops
- train_model(): full training driver with checkpointing and early stopping
- load_checkpoint(): reload a trained model

Changes vs original:
- Updated torch.cuda.amp imports to new torch.amp API (silences FutureWarnings)
- Added use_amp flag throughout for selective FP16/FP32 training
  (required because FP16 produces NaN losses for ResNet50 on Turing GPUs)
"""

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
import timm


# =====================================================================
# Model factory
# =====================================================================

# Map of friendly name -> timm model identifier
MODEL_REGISTRY = {
    "resnet50":      "resnet50",
    "mobilenet_v2":  "mobilenetv2_100",
    "vit_base":      "vit_base_patch16_224",
}

# Per-model recommended hyperparameters (from Decision Log)
MODEL_CONFIGS = {
    "resnet50":     {"lr": 1e-4, "physical_batch": 16, "accum_steps": 2},
    "mobilenet_v2": {"lr": 1e-4, "physical_batch": 32, "accum_steps": 1},
    "vit_base":     {"lr": 5e-5, "physical_batch": 8,  "accum_steps": 4},
}

EFFECTIVE_BATCH_SIZE = 32  # consistent across all models


def get_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """
    Create a model with classifier head replaced for `num_classes`.

    Uses timm for consistent API across architectures. timm's `num_classes`
    argument automatically replaces the final classifier layer.
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_REGISTRY)}")

    timm_name = MODEL_REGISTRY[name]
    model = timm.create_model(
        timm_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )
    return model


# =====================================================================
# Efficiency metrics
# =====================================================================

def count_parameters(model: nn.Module) -> dict:
    """Count total and trainable parameters in millions."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params_M": total / 1e6,
        "trainable_params_M": trainable / 1e6,
    }


def measure_inference_latency(model: nn.Module, device: str,
                              input_size: tuple = (1, 3, 224, 224),
                              n_warmup: int = 10, n_runs: int = 100) -> dict:
    """
    Measure inference latency (single image) in milliseconds.
    Uses warm-up runs to avoid measuring CUDA initialisation overhead.
    """
    model.eval()
    model.to(device)
    dummy = torch.randn(*input_size, device=device)

    # Warm-up
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(dummy)

    # Measure
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    timings = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(dummy)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            timings.append((time.perf_counter() - t0) * 1000)  # ms

    return {
        "latency_ms_mean": float(np.mean(timings)),
        "latency_ms_std": float(np.std(timings)),
        "latency_ms_p50": float(np.percentile(timings, 50)),
        "latency_ms_p95": float(np.percentile(timings, 95)),
    }


# =====================================================================
# Training and validation loops
# =====================================================================

def train_one_epoch(model, loader, criterion, optimiser, scaler, device,
                    accum_steps: int = 1, use_amp: bool = True) -> dict:
    """
    Train for one epoch. Returns dict of per-epoch metrics.

    Args:
        use_amp: If True, use mixed-precision (FP16) training via torch.amp.
                 If False, train in full FP32 (slower but numerically stable
                 for models that suffer FP16 underflow on Turing GPUs).
    """
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    optimiser.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc="train", leave=False)

    for step, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Forward pass — autocast respects `enabled` flag
        with autocast(device_type="cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels) / accum_steps

        # Backward pass — scaled if FP16, plain if FP32
        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # Optimiser step every accum_steps
        if (step + 1) % accum_steps == 0:
            if use_amp:
                scaler.step(optimiser)
                scaler.update()
            else:
                optimiser.step()
            optimiser.zero_grad(set_to_none=True)

        # Stats
        with torch.no_grad():
            preds = logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)
            total_loss += loss.item() * accum_steps * labels.size(0)

        pbar.set_postfix(loss=f"{total_loss / total_samples:.4f}",
                         acc=f"{total_correct / total_samples:.4f}")

    # Final partial batch (if dataset isn't an exact multiple of accum_steps)
    if len(loader) % accum_steps != 0:
        if use_amp:
            scaler.step(optimiser)
            scaler.update()
        else:
            optimiser.step()
        optimiser.zero_grad(set_to_none=True)

    return {
        "train_loss": total_loss / total_samples,
        "train_acc": total_correct / total_samples,
    }


@torch.no_grad()
def validate(model, loader, criterion, device, desc: str = "val",
             use_amp: bool = True) -> dict:
    """
    Run validation. Returns loss, accuracy, macro-F1, and predictions/labels.

    Args:
        use_amp: If True, use mixed precision for faster inference.
                 If False, run in full FP32.
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_labels = []

    for images, labels in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device_type="cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        preds = logits.argmax(dim=1)
        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return {
        f"{desc}_loss": total_loss / total_samples,
        f"{desc}_acc": accuracy_score(all_labels, all_preds),
        f"{desc}_macro_f1": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        f"{desc}_preds": all_preds,
        f"{desc}_labels": all_labels,
    }


# =====================================================================
# Training driver with checkpointing, early stopping, logging
# =====================================================================

@dataclass
class TrainingConfig:
    model_name: str
    num_classes: int
    epochs: int = 10
    early_stop_patience: int = 3
    weight_decay: float = 0.01
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    use_amp: bool = True

    # Filled in from MODEL_CONFIGS at training time
    lr: float = field(init=False)
    physical_batch: int = field(init=False)
    accum_steps: int = field(init=False)

    def __post_init__(self):
        cfg = MODEL_CONFIGS[self.model_name]
        self.lr = cfg["lr"]
        self.physical_batch = cfg["physical_batch"]
        self.accum_steps = cfg["accum_steps"]


def train_model(model_name: str, train_loader, val_loader, num_classes: int,
                device: str = "cuda", epochs: int = 10,
                early_stop_patience: int = 3, use_amp: bool = True) -> dict:
    """
    Full training driver.

    Args:
        use_amp: If True, train with mixed precision (FP16). Default for most
                 models. Set to False for ResNet50 on Turing-architecture GPUs
                 (e.g. GTX 1650), where FP16 produces NaN losses.

    - Builds model via factory
    - Trains with optional mixed precision + grad accumulation
    - Saves best checkpoint by val_acc
    - Early stops if no improvement for `early_stop_patience` epochs
    - Logs per-epoch metrics to JSON
    """
    config = TrainingConfig(
        model_name=model_name,
        num_classes=num_classes,
        epochs=epochs,
        early_stop_patience=early_stop_patience,
        use_amp=use_amp,
    )

    Path(config.checkpoint_dir).mkdir(exist_ok=True)
    Path(config.log_dir).mkdir(exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"  Precision: {'FP16 (mixed)' if use_amp else 'FP32 (full)'}")
    print(f"  LR: {config.lr}, physical batch: {config.physical_batch}, "
          f"accum: {config.accum_steps}, effective batch: "
          f"{config.physical_batch * config.accum_steps}")
    print(f"{'='*60}")

    # Build model
    model = get_model(model_name, num_classes).to(device)

    param_info = count_parameters(model)
    print(f"  Parameters: {param_info['total_params_M']:.2f}M total, "
          f"{param_info['trainable_params_M']:.2f}M trainable")

    # Optimiser, scheduler, loss
    optimiser = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimiser, T_max=epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    # GradScaler is only meaningful when use_amp=True. Created always so the
    # function signature stays consistent, but only used when use_amp=True.
    scaler = GradScaler(device="cuda", enabled=use_amp)

    # Training loop
    history = []
    best_val_acc = 0.0
    best_epoch = -1
    epochs_without_improvement = 0
    checkpoint_path = Path(config.checkpoint_dir) / f"{model_name}_best.pth"

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimiser, scaler, device,
            accum_steps=config.accum_steps, use_amp=use_amp,
        )
        val_metrics = validate(model, val_loader, criterion, device, desc="val",
                               use_amp=use_amp)
        scheduler.step()

        epoch_time = time.time() - epoch_start
        current_lr = scheduler.get_last_lr()[0]

        epoch_log = {
            "epoch": epoch,
            "epoch_time_sec": epoch_time,
            "lr": current_lr,
            **train_metrics,
            "val_loss": val_metrics["val_loss"],
            "val_acc": val_metrics["val_acc"],
            "val_macro_f1": val_metrics["val_macro_f1"],
        }
        history.append(epoch_log)

        print(f"Epoch {epoch:2d}/{epochs} | {epoch_time:.0f}s | "
              f"train_loss={train_metrics['train_loss']:.4f} "
              f"train_acc={train_metrics['train_acc']:.4f} | "
              f"val_loss={val_metrics['val_loss']:.4f} "
              f"val_acc={val_metrics['val_acc']:.4f} "
              f"val_f1={val_metrics['val_macro_f1']:.4f} | "
              f"lr={current_lr:.2e}")

        # Checkpointing
        if val_metrics["val_acc"] > best_val_acc:
            best_val_acc = val_metrics["val_acc"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "model_name": model_name,
                "val_acc": best_val_acc,
                "val_macro_f1": val_metrics["val_macro_f1"],
                "config": asdict(config),
            }, checkpoint_path)
            print(f"   -> New best val_acc {best_val_acc:.4f}, checkpoint saved")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stop_patience:
                print(f"   -> Early stopping (no improvement for "
                      f"{early_stop_patience} epochs)")
                break

    # Save log
    log_path = Path(config.log_dir) / f"{model_name}_training_log.json"
    with open(log_path, "w") as f:
        json.dump({
            "model_name": model_name,
            "config": asdict(config),
            "param_info": param_info,
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
            "history": history,
        }, f, indent=2)

    return {
        "checkpoint_path": str(checkpoint_path),
        "log_path": str(log_path),
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "param_info": param_info,
    }


def load_checkpoint(model_name: str, num_classes: int, device: str = "cuda",
                    checkpoint_dir: str = "checkpoints") -> nn.Module:
    """Reload a trained model from its best checkpoint."""
    checkpoint_path = Path(checkpoint_dir) / f"{model_name}_best.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = get_model(model_name, num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model



# =====================================================================
# Evaluation helpers
# =====================================================================

def evaluate_on_loader(model: nn.Module, loader, device: str,
                      use_amp: bool = True) -> dict:
    """
    Run inference on every batch of `loader` and return predictions + labels.
    
    Returns a dict with:
        - 'preds': list of predicted class indices (int)
        - 'labels': list of true class indices (int)
        - 'probs': numpy array of softmax probabilities, shape (N, num_classes)
    """
    model.eval()
    model.to(device)
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="evaluating", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            with autocast(device_type="cuda", enabled=use_amp):
                logits = model(images)
            
            probs = torch.softmax(logits.float(), dim=1)  # ensure FP32 for numpy
            preds = probs.argmax(dim=1)
            
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_probs.append(probs.cpu().numpy())
    
    return {
        "preds": all_preds,
        "labels": all_labels,
        "probs": np.concatenate(all_probs, axis=0),
    }