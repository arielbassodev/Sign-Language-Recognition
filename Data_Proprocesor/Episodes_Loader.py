import random
from Data_Proprocesor.Data_loading import *
from lsfb_dataset import LSFBIsolConfig, LSFBIsolLandmarks
from collections import defaultdict
import torch
from torch.utils.data import Dataset, DataLoader

#train_data = LSFBIsolLandmarks(LSFBIsolConfig(
#    root="C:/Users/abassoma/Documents/Dataset/Lsfb_dataset/isol",
#    split="mini_sample",
#    n_labels=500,
#    sequence_max_length=50
#))
class EpisodicDataset(Dataset):

    def __init__(self, n_ways, n_shot, dataset, n_episodes):
        super().__init__()
        self.n_ways = n_ways
        self.n_shot = n_shot
        self.n_episodes = n_episodes
        self.dataset = dataset
        self.loading = DataLoading(self.dataset, self.n_ways)
        feature, target, masks = self.loading.data_preparation()
        self.class_data = defaultdict(list)
        for f, t, m in zip(feature, target, masks):
            self.class_data[t].append((f, m))
       # self.classes = list(self.class_data.keys())
        self.classes = [
            cls for cls, samples in self.class_data.items()
            if len(samples) >= 2 * self.n_shot
        ]

    def __len__(self):
        return self.n_episodes

    def truncate(seq, length):
        return seq[:length]


    def __getitem__(self, index):
        episode_class = random.sample(self.classes, self.n_ways)

        support_feature, support_target, support_mask = [], [], []
        query_feature, query_target, query_mask = [], [], []

        for cls in episode_class:
            sample = self.class_data[cls]
            episode_sample = random.sample(sample, len(sample))
            support = episode_sample[:self.n_shot]
            query = episode_sample[self.n_shot:2 * self.n_shot]

            for f, m in support:
                support_feature.append(torch.tensor(f))
                support_mask.append(torch.tensor(m))
                support_target.append(cls)

            for f, m in query:
                query_feature.append(torch.tensor(f))
                query_mask.append(torch.tensor(m))
                query_target.append(cls)

        return (
        torch.stack(support_feature),
        torch.tensor(support_target),
        torch.stack(support_mask),
        torch.stack(query_feature),
        torch.tensor(query_target),
        torch.stack(query_mask),
    )


#dt = EpisodicDataset(2, 2, train_data, 2)
#loader = DataLoader(dt, batch_sampler=None)

#for batch in loader:
#    (s_feat, s_target, s_mask, q_feat, q_target, q_mask) = batch
#    s_feat = s_feat.squeeze(0)
#    ez = zip(s_feat, s_mask, s_mask)
#    for e1, t1, m1 in ez:
#      print(e1.shape)
#      print(t1.shape)
#      print(m1.shape)
#      break