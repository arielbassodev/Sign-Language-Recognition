# B, N, C, D
import math
import random
import numpy as np
import copy
import torch
from sign_language_tools.pose.transform import *

def shape_sign(sign):
    batch, frame, num_points = sign.shape
    ld = num_points // 2
    sign = sign.view(batch, frame, ld, 2)
    return sign

def reshape_sign(sign):
    batch, frame, num_points, dim = sign.shape
    sign = sign.view(batch, frame, num_points*dim)
    return sign


class Rotation:
    def __init__(self):
        self.angle = random.uniform(-math.pi, math.pi)

    def __call__(self, sign):
        sign = shape_sign(sign)
        cos = math.cos(self.angle)
        sin = math.sin(self.angle)
        R = torch.tensor([[cos, -sin],
                          [sin,  cos]], dtype=sign.dtype, device=sign.device)
        sign = torch.matmul(sign, R)
        return reshape_sign(sign)


class Scaling:
    def __init__(self, min_scale=0.8, max_scale=1.2):
        self.scale = random.uniform(min_scale, max_scale)

    def __call__(self, sign):
        sign = shape_sign(sign)
        sign = sign * self.scale
        return reshape_sign(sign)


class Translate:
    def __init__(self):
        self.tx = random.uniform(-1, 1)
        self.ty = random.uniform(-1, 1)

    def __call__(self, sign):
        sign = shape_sign(sign)
        sign[:,:,:, 0] += self.tx
        sign[:,:,:, 1] += self.ty
        return reshape_sign(sign)

class SpeedChange:
    def __init__(self, min_speed=0.8, max_speed=1.2):
        self.speed = random.uniform(min_speed, max_speed)

    def __call__(self, sign):
        B, F, D = sign.shape
        new_length = int(F / self.speed)
        indices = torch.linspace(0, F - 1, new_length)
        indices = indices.long().clamp(0, F - 1)
        sign = sign[:, indices, :]
        return sign

class Flip:

    def __call__(self, sign):
        sign = shape_sign(sign)
        sign[..., 0] *= -1
        return reshape_sign(sign)

class Noise:

    def __init__(self):
        self.scale = random.uniform(0.01, 0.05)

    def __call__(self, sign):
        sign = shape_sign(sign)
        noise = torch.randn_like(sign) * self.scale
        sign = sign + noise
        return reshape_sign(sign)

class Shuffle:

    def __init__(self, fp, sp):
        self.first_part = fp
        self.second_part = sp

    def __call__(self, sign):
        sign = shape_sign(sign)
        sign_copy = sign.clone()
        first_idx = torch.randperm(self.first_part)
        second_idx = self.first_part + torch.randperm(self.second_part)
        sign_copy[:, :self.first_part, :] = sign[:, first_idx, :]
        sign_copy[:, self.first_part:self.first_part+self.second_part, :] = sign[:, second_idx, :]
        return reshape_sign(sign_copy)


def Create_Augmentation():
    rotation = Rotation()
    translation = Translate()
    noise = Noise()
    shuffle = Shuffle(4,3)
    flip = Flip()
    speech_change = SpeedChange()
    scaling = Scaling(min_scale=0.8, max_scale=1.2)
    augmentation = [rotation, translation, noise, shuffle, flip, speech_change]



if __name__ == '__main__':
    x = torch.randn(128,50,20)
    elemen = x[1][1]
    print(elemen)
    t =Shuffle(4,5)
    y = t(x)
    print(y[1][1])
    print(y.shape)









