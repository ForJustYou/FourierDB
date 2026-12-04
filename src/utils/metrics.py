import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def R2(pred, true):
    """R squared per output channel, averaged equally across channels.

    The last axis is the channel axis; preceding window/horizon axes are samples.
    Constant targets use the finite convention: 1 for perfect predictions, else 0.
    """
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    if pred.shape != true.shape:
        raise ValueError('R2 prediction and target shapes must match')
    channels = true.shape[-1] if true.ndim > 1 else 1
    pred, true = pred.reshape(-1, channels), true.reshape(-1, channels)
    if len(true) < 2:
        return np.nan
    residual = np.sum((pred - true) ** 2, axis=0)
    variance = np.sum((true - true.mean(axis=0)) ** 2, axis=0)
    scores = np.ones(channels, dtype=np.float64)
    nonconstant = variance != 0
    scores[nonconstant] = 1 - residual[nonconstant] / variance[nonconstant]
    scores[~nonconstant & (residual != 0)] = 0
    return float(np.mean(scores))


def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))


def SMAPE(pred, true) -> float:
    return np.mean(
            np.abs(pred - true) / 
            ((np.abs(pred) + np.abs(true))/2)
        )*100


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    return mae, mse, rmse, mape, mspe
