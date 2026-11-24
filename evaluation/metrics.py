"""Avaliação em pontos CFD reservados, nunca usados na supervisão."""
import numpy as np
import torch


def evaluate(model, reference, batch_size=4096):
    if reference is None:
        return {"reference_available": False}, None
    indices = reference["test_indices"]
    coordinates, expected = reference["x"][indices], reference["y"][indices]
    parameter = next(model.parameters())
    predictions = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for start in range(0, len(coordinates), batch_size):
            x = torch.as_tensor(coordinates[start:start+batch_size],
                                 device=parameter.device, dtype=parameter.dtype)
            predictions.append(model(x).cpu().numpy())
    model.train(was_training)
    predicted = np.concatenate(predictions)
    if not np.isfinite(predicted).all():
        raise FloatingPointError("Previsões não finitas na avaliação")
    metrics = dict(reference_available=True, split="held_out", count=len(indices), fields={})
    for i, name in enumerate(("u", "v", "p")):
        error = predicted[:, i] - expected[:, i]
        denominator = np.linalg.norm(expected[:, i])
        metrics["fields"][name] = dict(mae=float(np.abs(error).mean()),
                rmse=float(np.sqrt(np.mean(error**2))),
                relative_l2=float(np.linalg.norm(error)/denominator) if denominator > 1e-14 else None,
                unit="Pa" if name == "p" else "m/s")
    return metrics, dict(x=coordinates, expected=expected, predicted=predicted, indices=indices)
