from collections import defaultdict
import torch

def compute_prototypes(feature, target):
    prototypes = {}
    classes = torch.unique(target)
    for c in classes:
        mask = target == c
        prototypes[c.item()] = torch.mean(feature[mask], dim=0)
    return prototypes

def prototypical_loss(query_feature, query_target, prototypes):
    episode_classes = torch.unique(query_target)
    prototype_matrix = torch.stack([prototypes[elem.item()] for elem in  episode_classes])
    d_all = torch.cdist(query_feature, prototype_matrix)
    class_to_idx = {c.item(): i for i, c in enumerate(episode_classes)}
    target_idx = torch.tensor(
        [class_to_idx[t.item()] for t in query_target],
        device=query_feature.device
    )

    d_pos = d_all[torch.arange(d_all.size(0)), target_idx]
    per_sample = d_pos + torch.logsumexp(-d_all, dim=1)

    N_C = episode_classes.size(0)
    N_Q = query_feature.size(0)

    loss = per_sample.sum() / (N_C * N_Q)
    return loss
