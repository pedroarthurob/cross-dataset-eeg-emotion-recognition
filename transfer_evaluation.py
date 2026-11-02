"""Target evaluation with sample-aligned prediction-confidence-aware TTA."""
import numpy as np
from scipy import signal
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
import torch


def normalize_features(values):
    values = np.asarray(values, dtype=np.float32)
    span = np.ptp(values, axis=1, keepdims=True)
    if not np.isfinite(values).all() or (span == 0).any():
        raise ValueError('PSD não finita ou constante; normalização indefinida.')
    return ((values - values.min(axis=1, keepdims=True)) / span * 2 - 1).astype(np.float32)


def binary_target_labels(dataset, labels):
    labels = np.asarray(labels).reshape(-1)
    if not np.isfinite(labels).all():
        raise ValueError('Rótulos de avaliação não finitos.')
    if dataset == 'DEAP':
        # The distributed files include ratings below nominal 1, including 0.
        if ((labels < 0) | (labels > 9)).any():
            raise ValueError('Valência DEAP fora do intervalo observado 0 a 9.')
        return np.ones(len(labels), dtype=bool), (labels > 4.5).astype(np.int64)
    if dataset != 'SEED' or not np.isin(labels, (0, 1, 2)).all():
        raise ValueError('Dataset ou rótulos SEED inválidos.')
    keep = labels != 1
    return keep, (labels[keep] == 2).astype(np.int64)


def upstream_psd(windows, sampling_rate):
    """Vectorize the authors' Hann(2*fs), FFT(n=fs), sequential-band formula.

    n=fs truncates the window. This intentionally preserves the published code,
    not a new PSD definition; the paper/code difference is recorded in the audit.
    """
    windows = windows.to(dtype=torch.float32)
    length = windows.shape[-1]
    hann = np.array([0.5 - 0.5 * np.cos(2 * np.pi * n / (length + 1))
                     for n in range(1, length + 1)])
    hann = torch.from_numpy(hann).to(windows.device)
    magnitude = torch.fft.fft(windows * hann, n=sampling_rate, dim=-1)[..., :sampling_rate // 2].abs()
    bands = []
    for first, last in zip((1, 4, 8, 14, 31), (4, 8, 14, 31, 50)):
        energy = torch.zeros_like(magnitude[..., 0])
        for index in range(first - 1, last):
            energy = energy + magnitude[..., index].square()
        bands.append(energy / (last - first + 1))
    return torch.stack(bands, dim=-1).flatten(1).cpu().numpy().astype(np.float32)


def augmentation_mask(probabilities, first_logits, second_logits, discrepancy_threshold, entropy_threshold=0.9):
    entropy = -(probabilities * probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log2()).sum(dim=1)
    distances = (first_logits - second_logits).norm(dim=1)
    return (entropy >= entropy_threshold) & (distances > discrepancy_threshold)


@torch.no_grad()
def predict_with_tta(networks, features, raw, sampling_rate, discrepancy_threshold, entropy_threshold=0.9):
    device = next(networks[0].parameters()).device
    inputs = torch.as_tensor(normalize_features(features), device=device).unsqueeze(1)
    embeddings = networks[0](inputs)
    first, first_logits = networks[1](embeddings)
    second, second_logits = networks[2](embeddings)
    probabilities = (first + second) / 2
    if not torch.isfinite(probabilities).all():
        raise RuntimeError('Predições não finitas.')
    original = probabilities.argmax(dim=1)
    selected = augmentation_mask(probabilities, first_logits, second_logits,
                                 discrepancy_threshold, entropy_threshold)
    indices = torch.where(selected)[0]
    final = original.clone()
    if not len(indices):
        return original.cpu().numpy(), final.cpu().numpy(), 0
    # Both filters have already been applied: raw and predictions stay aligned.
    windows = torch.as_tensor(np.array(raw[indices.cpu().numpy()]), device=device, dtype=torch.float32)
    votes = [original[indices]]
    transforms = [(windows + torch.normal(mean=0.0, std=std, size=windows.shape).to(device), sampling_rate)
                  for std in (0.1, 0.5, 0.9)]
    for multiplier in (2, 3):
        resampled = signal.resample_poly(windows.cpu().numpy(), multiplier, 1, axis=-1)
        transforms.append((torch.as_tensor(resampled, device=device), sampling_rate * multiplier))
    for transformed, rate in transforms:
        psd = upstream_psd(transformed, rate)
        augmented = torch.as_tensor(normalize_features(psd), device=device).unsqueeze(1)
        embedding = networks[0](augmented)
        prediction = (networks[1](embedding)[0] + networks[2](embedding)[0]) / 2
        if not torch.isfinite(prediction).all():
            raise RuntimeError('Predições PC-TTA não finitas.')
        votes.append(prediction.argmax(dim=1))
    final[indices] = torch.stack(votes).mode(dim=0).values
    return original.cpu().numpy(), final.cpu().numpy(), len(indices)


def classification_metrics(truth, predicted):
    return {'samples': len(truth), 'accuracy': float(accuracy_score(truth, predicted)),
            'balanced_accuracy': float(balanced_accuracy_score(truth, predicted)),
            'macro_f1': float(f1_score(truth, predicted, average='macro', zero_division=0)),
            'confusion_matrix': confusion_matrix(truth, predicted, labels=[0, 1]).tolist()}


@torch.no_grad()
def evaluate_dataset(networks, dataset, directory, subjects, discrepancy_threshold, progress=None,
                     batch_size=64, entropy_threshold=0.9, label_directory=None, prediction_directory=None,
                     seed_channel_order='native', raw_directory=None):
    modes = [network.training for network in networks]
    for network in networks:
        network.eval()
    records, truths, originals, predictions = [], [], [], []
    try:
        for subject in subjects:
            features = np.load(directory / f'PSD_sub_{subject}.npy', mmap_mode='r')
            labels = np.load((directory if label_directory is None else label_directory) /
                             f'labels_sub_{subject}.npy', mmap_mode='r')
            if len(labels) != len(features):
                raise ValueError('Rótulos e características desalinhados.')
            raw = np.load((directory if raw_directory is None else raw_directory) /
                          f'Data_Orig_sub_{subject}.npy', mmap_mode='r')
            if len(raw) != len(features):
                raise ValueError('Sinais e características desalinhados.')
            keep, truth = binary_target_labels(dataset, labels)
            rows = np.flatnonzero(keep)
            plain, augmented, count = [], [], 0
            for start in range(0, len(rows), batch_size):
                selected = rows[start:start + batch_size]
                batch_features, batch_raw = features[selected], raw[selected]
                if dataset == 'SEED' and seed_channel_order != 'native':
                    from domain_alignment import align_features, align_raw
                    batch_features = align_features(batch_features, seed_channel_order)
                    batch_raw = align_raw(batch_raw, seed_channel_order)
                before, after, used = predict_with_tta(networks, batch_features, batch_raw,
                                                       128 if dataset == 'DEAP' else 200,
                                                       discrepancy_threshold, entropy_threshold)
                plain.extend(before.tolist()); augmented.extend(after.tolist()); count += used
            record = {'subject': str(subject), 'without_tta': classification_metrics(truth, plain),
                      'with_pc_tta': classification_metrics(truth, augmented), 'augmented_windows': count}
            if prediction_directory is not None:
                prediction_directory.mkdir(parents=True, exist_ok=True)
                np.savez(prediction_directory / f'{subject}.npz', rows=rows, truth=truth,
                         without_tta=np.asarray(plain), with_pc_tta=np.asarray(augmented))
            records.append(record); truths.extend(truth.tolist()); originals.extend(plain); predictions.extend(augmented)
            if progress:
                progress(record)
        return {'dataset': dataset, 'subjects': records,
                'without_tta': classification_metrics(truths, originals),
                'with_pc_tta': classification_metrics(truths, predictions),
                'subject_mean_accuracy': float(np.mean([row['with_pc_tta']['accuracy'] for row in records])),
                'augmented_windows': sum(row['augmented_windows'] for row in records)}
    finally:
        for network, mode in zip(networks, modes):
            network.train(mode)
