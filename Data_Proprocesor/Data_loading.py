import numpy as np
import torch
from lsfb_dataset import LSFBIsolConfig, LSFBIsolLandmarks
from sympy.physics.units import length
from  torch.utils.data import DataLoader, Dataset, TensorDataset
import sign_language_tools.pose.transform.functional as F

class DataLoading:

    def __init__(self, dataset, batch_size):

        self.dataset = dataset
        self.batch_size = batch_size


    def data_preparation(self):
        features = []
        features = [np.concatenate((items['left_hand'], items['right_hand'], items['pose']), axis=1) for items, _ in self.dataset if items['left_hand'].shape[0] > 0]
        features = [items.reshape(items.shape[:-2] + (-1,)) for items in features]
        max_frame_length = max(frame.shape[0] for frame in features)
        frame_padded = [np.pad(items, ((0, max_frame_length - items.shape[0]), (0, 0)), mode='constant') for items in features]
        masks = [[False]*items.shape[0] + [True]*(max_frame_length - items.shape[0]) for items in features]
        labels = [int(label) for sign, label in self.dataset if sign['left_hand'].shape[0] >0]
        #tensor_frame = torch.Tensor(frame_padded)
        #tensor_label = torch.Tensor(labels)
        #mask = torch.Tensor(masks)
        return frame_padded, labels, masks

    def build_dataset_from_tensor(self, feature_tensor, target_tensor, masks):
        dataset = TensorDataset(feature_tensor, target_tensor, masks)
        return dataset

    def build_data_loader(self,dataset, batch_size):
        train_dataset = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        return train_dataset

    def __call__(self, *args, **kwargs):
        tensor_frame, tensor_label, masks = self.data_preparation()
        tensor_frame = torch.tensor(tensor_frame)
        tensor_label = torch.tensor(tensor_label)
        masks = torch.tensor(masks)
        data = self.build_dataset_from_tensor(tensor_frame, tensor_label, masks)
        dataloader = DataLoader(data, batch_size=self.batch_size, shuffle=True)
        return dataloader

if __name__ == '__main__':
    dataset = LSFBIsolLandmarks(LSFBIsolConfig(
        root="C:/Users/abassoma/Documents/Dataset/Lsfb_dataset/isol",
        split="mini_sample",
        n_labels=500,
        sequence_max_length=50
    ))

    loader = DataLoading(dataset, batch_size=128)()
    for batch in loader:
        s,f,m = batch

        #points = dim // 2
        print(s.shape[0], s.shape[1], s.shape[2])
        print(f.shape)
        print(m.shape)
        batch, frames, dim = s.shape
        points = dim // 2

        data = s.view(batch, frames, points, 2)
        data_f = data.view(batch, frames, dim)
        print(data.shape)
        print(data_f.shape)
        break