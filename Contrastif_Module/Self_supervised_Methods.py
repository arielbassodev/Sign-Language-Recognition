import torch
import torch.nn as nn

class SelfSupervisedMethods(nn.Module):
    def __init__(self, backbone, head_projection):
        super().__init__()
        self.backbone = backbone
        self.head_projection = head_projection

    def encode(self, x):
        x = self.backbone(x)
        x = self.head_projection(x)
        return x

class Projection(nn.Module):
    def __init__(self, in_feature, hidden_feature, out_feature):
        super().__init__()
        self.fc1 = nn.Linear(in_feature, hidden_feature)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_feature, out_feature)
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x
