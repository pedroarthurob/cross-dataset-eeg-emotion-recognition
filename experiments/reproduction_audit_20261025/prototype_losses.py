"""Experimental minibatch prototypes, not the released NumPy centroid loss.

Only classes observed in a batch contribute. No target truth is accepted.
The released confidence/discrepancy filters choose the target features.
"""
import torch


def prototype_losses(source_features, source_labels, target_features, pseudo_labels,
                     margin=50.):
    zero = source_features.sum() * 0 + target_features.sum() * 0
    def centers(features, labels):
        return {c: features[labels == c].mean(0) for c in (0, 1)
                if bool((labels == c).any())}
    source = centers(source_features, source_labels)
    target = centers(target_features, pseudo_labels)
    def separate(values):
        if len(values) != 2:
            return zero
        return torch.relu(margin - torch.linalg.vector_norm(values[0] - values[1]))
    common = sorted(source.keys() & target.keys())
    align = torch.stack([torch.linalg.vector_norm(source[c]-target[c]) for c in common]).mean() if common else zero
    return .1 * separate(source), .1 * separate(target), .5 * align
