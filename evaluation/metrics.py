"""Metricas CFD em particoes fixas; unidades SI, sem ajustar o gauge da saida."""
import numpy as np
import torch


def field_metrics(expected, predicted, volumes=None, scales=None):
    result = {}
    for i, name in enumerate(('u', 'v', 'p')):
        target = expected[:, i].astype(np.float64)
        error = predicted[:, i].astype(np.float64) - target
        denominator = np.linalg.norm(target)
        rmse = float(np.sqrt(np.mean(error**2)))
        item = dict(mae=float(np.abs(error).mean()), rmse=rmse,
                    max_abs=float(np.max(np.abs(error))),
                    relative_l2=float(np.linalg.norm(error)/denominator) if denominator > 1e-14 else None,
                    unit='Pa' if name == 'p' else 'm/s')
        if scales is not None:
            item['nrmse'] = rmse/scales[i]
        if volumes is not None:
            mse = float(np.average(error**2, weights=volumes))
            norm = float(np.average(target**2, weights=volumes))
            item.update(weighted_rmse=float(np.sqrt(mse)),
                        weighted_relative_l2=float(np.sqrt(mse/norm)) if norm > 1e-28 else None)
            if scales is not None:
                item['weighted_nrmse'] = item['weighted_rmse']/scales[i]
        result[name] = item
    return result


def evaluate(model, reference, batch_size=4096, *, problem=None, split='test'):
    if reference is None:
        return {'reference_available': False}, None
    if split not in ('validation', 'test'):
        raise ValueError('split deve ser validation ou test')
    indices = reference[split+'_indices']
    coordinates, expected = reference['x'][indices], reference['y'][indices]
    if not len(indices):
        raise ValueError('Particao de avaliacao vazia')
    parameter = next(model.parameters())
    predictions = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(coordinates), batch_size):
                x = torch.as_tensor(coordinates[start:start+batch_size], device=parameter.device, dtype=parameter.dtype)
                predictions.append(model(x).cpu().numpy())
    finally:
        model.train(was_training)
    predicted = np.concatenate(predictions)
    if not np.isfinite(predicted).all():
        raise FloatingPointError('Previsoes nao finitas na avaliacao')
    weights = reference.get('cell_volumes')
    weights = None if weights is None else weights[indices]
    scales = None if problem is None else [problem.mean_velocity]*2 + [problem.density*problem.mean_velocity**2]
    fields = field_metrics(expected, predicted, weights, scales)
    metrics = dict(reference_available=True, split=split, count=len(indices),
                   volume_weighted_available=weights is not None, fields=fields)
    output = dict(x=coordinates, expected=expected, predicted=predicted, indices=indices)
    if weights is not None:
        output['cell_volumes'] = weights
    if problem is not None:
        x,y = coordinates[:,0], coordinates[:,1]
        r = np.hypot(x-problem.center_x, y-problem.center_y)
        R,D = problem.diameter/2,problem.diameter
        masks = {'cylinder': (r>=R)&(r<=2*R),
                 'wake': (x>=problem.center_x+R)&(x<=problem.center_x+8*D)&(np.abs(y-problem.center_y)<=1.5*D)}
        metrics['regions'] = {name: dict(count=int(mask.sum()), fields=field_metrics(expected[mask], predicted[mask],
                  None if weights is None else weights[mask], scales) if mask.any() else {}) for name,mask in masks.items()}
        metrics['selection_score'] = float(np.mean([item.get('weighted_nrmse', item['nrmse'])**2 for item in fields.values()]))
    return metrics, output
