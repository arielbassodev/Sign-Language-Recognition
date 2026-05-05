import torch
import torch.optim as optim
import torch.nn as nn
from torch.optim.lr_scheduler import LRScheduler

class Linear_Scheduler(LRScheduler):
    # 0.06931, 414
    def __init__(self, optimizer,last_epoch=-1):
        self.warm_max = 25
        self.optimizer = optimizer
        self.init_lr = 0.0001
        self.max_lr = 0.01
        self.last_epoch = last_epoch
        self.total_steps = 50
        self.end_lr = 0.01
        super(Linear_Scheduler, self).__init__(optimizer)

    def get_lr(self):
        if self.last_epoch <= 0 :
            return [self.init_lr]
        if self.last_epoch < self.warm_max:
            return [self.init_lr + (self.max_lr - self.init_lr) * (self.last_epoch / self.warm_max)]
        if self.last_epoch >= self.warm_max:
            decay_steps = (self.last_epoch - self.warm_max) // 5
            lr = self.init_lr * (0.5 ** decay_steps)
            return [lr]
            #return [self.max_lr - (self.max_lr - self.init_lr)*(self.last_epoch / self.total_steps) ]
            #return  [self.end_lr]

