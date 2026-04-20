---
name: runelog
description: Integrate RuneLog experiment tracking into ML training code for reproducible, local-first logging of parameters, metrics, and artifacts. Use this skill for experiment tracking and model reproducibility.
---

This skill guides integration of RuneLog into ML training pipelines to create reproducible, local-first experiment logs stored on the filesystem. Implement production-grade tracking that captures training runs without disrupting the ML workflow.

The user provides ML code that needs experiment tracking: training scripts, notebooks, evaluation pipelines, or model development workflows. They may specify what to track or where to store logs.

## Core API Pattern

RuneLog uses a simple, filesystem-based API:

```python
from runelog import get_tracker

tracker = get_tracker(path="./experiments")  # defaults to current directory

with tracker.start_run(experiment_name="my-experiment"):
    tracker.log_parameter("learning_rate", 1e-3)
    tracker.log_metric("train/loss", 0.42)
    # Training code here
```

**Essential methods** (verified in codebase):
- `get_tracker(path=".")` - Initialize tracker with storage path
- `tracker.start_run(experiment_name="...")` - Context manager for run lifecycle
- `tracker.log_parameter(key, value)` - Log hyperparameters and configuration
- `tracker.log_metric(key, value)` - Log training/evaluation metrics

**Important**: Only use methods confirmed to exist in the RuneLog codebase. If additional functionality is needed (artifacts, model registry, tags), verify the exact API by inspecting `src/runelog/runelog.py` first.

## Integration Guidelines

Focus on clean integration that enhances reproducibility without compromising training:

- **Tracker Initialization**: Create tracker near program start with an explicit storage path. Organize by project with paths like `./experiments` or `./runs/{project_name}`.

- **Run Lifecycle**: Wrap each training run in a context manager to ensure proper cleanup. One training session = one run. The context manager guarantees the run closes even if training fails.

- **Parameter Logging**: Log all reproducibility-critical values at run start:
  - Hyperparameters: learning rate, batch size, architecture config
  - Environment: seed, dataset version, framework versions
  - Data: splits, preprocessing settings, augmentation flags
  - Organize with prefixes: `model.*`, `optim.*`, `data.*`, `train.*`

- **Metric Logging**: Track training and evaluation metrics during the run:
  - Use hierarchical naming: `train/loss`, `val/accuracy`, `test/f1`
  - Log at meaningful intervals (per epoch, not per batch unless needed)
  - Include both scalar metrics and relevant diagnostics

- **Graceful Degradation**: Logging failures should never crash training. Wrap logging calls to handle errors gracefully, warning the user while allowing the ML job to continue.

- **Naming Conventions**: 
  - Experiment names should be stable concepts: `"resnet50-cifar10"`, `"baseline-xgboost"`, `"transformer-v2"`
  - Metric keys use prefixes for clarity: `train/*`, `val/*`, `test/*`
  - Parameter keys group related settings: `model.layers`, `optim.lr`, `data.augment`

## Integration Pattern

Integrate RuneLog into the training lifecycle:

**Setup Phase**
- Import and initialize tracker with storage path
- Define experiment name (stable identifier for the conceptual experiment)

**Training Phase**
- Start run with context manager
- Log all parameters/config at the beginning
- Log metrics during training/validation loops
- Let the context manager handle cleanup

**Artifact Logging** (optional)
- If artifact logging is requested, verify the API method exists first
- Common artifacts: model checkpoints, plots, confusion matrices, config snapshots
- Only implement after confirming exact method signatures

**Model Registry** (optional)
- If model registry features are requested, verify API availability
- May include: register model, version, tag, retrieve operations
- Confirm methods exist in codebase before use

## Implementation Example

```python
from runelog import get_tracker

# Initialize once at program start
tracker = get_tracker(path="./experiments")

# Training code
config = {
    "learning_rate": 1e-3,
    "batch_size": 32,
    "epochs": 100,
    "model_type": "resnet50",
    "dataset": "cifar10-v2",
    "seed": 42
}

with tracker.start_run(experiment_name="resnet50-cifar10"):
    # Log all configuration
    for key, value in config.items():
        tracker.log_parameter(key, value)
    
    # Training loop
    for epoch in range(config["epochs"]):
        train_loss = train_epoch(model, train_loader)
        val_acc = validate(model, val_loader)
        
        tracker.log_metric("train/loss", train_loss)
        tracker.log_metric("val/accuracy", val_acc)
```

NEVER invent API methods that don't exist. The confirmed public API is minimal: `get_tracker`, `start_run`, `log_parameter`, `log_metric`. Any additional functionality must be verified in the source code before use.

Keep integrations focused on reproducibility essentials while maintaining clean, production-ready code that degrades gracefully.