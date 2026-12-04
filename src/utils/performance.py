"""Model-only inference timings, excluding loading and host/device transfers."""
import time
from contextlib import nullcontext
import numpy as np
import torch

PERFORMANCE_FIELDS = [
    'parameters_total', 'parameters_trainable', 'model_storage_mb', 'device', 'precision',
    'training_wall_seconds', 'training_epoch_mean_seconds', 'training_samples_per_second',
    'epochs_completed', 'training_peak_gpu_mb', 'inference_peak_gpu_mb',
    'inference_batch_size', 'inference_mean_ms', 'inference_median_ms', 'inference_p95_ms',
    'inference_ms_per_sample', 'inference_samples_per_second', 'profile_warmup', 'profile_repeats',
]

def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

def model_statistics(model, device, amp):
    tensors = list(model.parameters()) + list(model.buffers())
    return dict(parameters_total=sum(p.numel() for p in model.parameters()),
                parameters_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                model_storage_mb=sum(p.numel() * p.element_size() for p in tensors) / 2**20,
                device=(torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'),
                precision='amp' if amp and device.type == 'cuda' else 'float32')

def profile_inference(forward, batch_size, device, amp=False, warmup=10, repeats=50):
    if warmup < 0 or repeats <= 0:
        raise ValueError('Invalid inference profiling warmup/repeats')
    context = torch.cuda.amp.autocast if amp and device.type == 'cuda' else nullcontext
    with torch.no_grad(), context():
        for _ in range(warmup):
            forward()
        synchronize(device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        timings = []
        for _ in range(repeats):
            synchronize(device)
            start = time.perf_counter()
            forward()
            synchronize(device)
            timings.append((time.perf_counter() - start) * 1000)
    mean = float(np.mean(timings))
    return dict(inference_batch_size=batch_size, inference_mean_ms=mean,
                inference_median_ms=float(np.median(timings)), inference_p95_ms=float(np.percentile(timings, 95)),
                inference_ms_per_sample=mean / batch_size,
                inference_samples_per_second=batch_size * 1000 / mean,
                inference_peak_gpu_mb=(torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None),
                profile_warmup=warmup, profile_repeats=repeats)
