"""CPU training and inference for the released Morais et al. GPS classifier."""

import ast
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


UPSTREAM_SHA256 = "85accbc0eec791b4098f33486ce15898dda13e8a778771633b0c0160cd4d37ef"


def _published_model(upstream_file):
    path = Path(upstream_file)
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != UPSTREAM_SHA256:
        raise ValueError(f"Published model source differs from the pinned revision: {path}")
    # The upstream module also imports plotting and CUDA-only training helpers.
    # Compile its original model class in isolation to keep CPU inference portable.
    tree = ast.parse(source, filename=str(path))
    model_class, = [node for node in tree.body
                    if isinstance(node, ast.ClassDef) and node.name == "NN_FCN"]
    namespace = {"nn": torch.nn}
    exec(compile(ast.Module(body=[model_class], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["NN_FCN"](2, 64, 256, 5)


def _top_beam(model, coordinates):
    model.eval()
    with torch.inference_mode():
        return model(coordinates).argsort(dim=1, descending=True)[:, 0]


def fit_predict(upstream_file, gps, fit_rows, validation_rows, test_rows,
                fit_labels, validation_labels, seed):
    """Train against fit labels, select one epoch on validation, and predict test beams."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model = _published_model(upstream_file)

    gps = np.asarray(gps, dtype=np.float64)
    fit_gps = gps[fit_rows]
    minima, maxima = fit_gps.min(axis=0), fit_gps.max(axis=0)
    if not np.all(maxima > minima):
        raise ValueError("Each fit GPS coordinate must have positive range")
    scaled_fit = (fit_gps - minima) / (maxima - minima)
    train_x = torch.tensor(np.round(scaled_fit / 0.005) * 0.005, dtype=torch.float32)
    val_x = torch.tensor((gps[validation_rows] - minima) / (maxima - minima), dtype=torch.float32)
    test_x = torch.tensor((gps[test_rows] - minima) / (maxima - minima), dtype=torch.float32)
    train_y = torch.as_tensor(fit_labels, dtype=torch.long)
    val_y = torch.as_tensor(validation_labels, dtype=torch.long)

    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(0))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[20, 40], gamma=0.2)
    criterion = torch.nn.CrossEntropyLoss()
    best_hits = -1
    for epoch in range(1, 61):
        model.train()
        for coordinates, labels in loader:
            optimizer.zero_grad()
            criterion(model(coordinates), labels).backward()
            optimizer.step()
        hits = int((_top_beam(model, val_x) == val_y).sum().item())
        if hits > best_hits:
            best_epoch = epoch
            best_hits = hits
            best_state = copy.deepcopy(model.state_dict())
        schedule.step()

    model.load_state_dict(best_state)
    metadata = {
        "seed": int(seed),
        "best_epoch": best_epoch,
        "validation_accuracy": best_hits / len(val_y),
        "scaler_min": minima.tolist(),
        "scaler_max": maxima.tolist(),
        "num_parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    return _top_beam(model, test_x).numpy(), metadata
