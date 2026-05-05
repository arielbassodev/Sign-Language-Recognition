from bs4 import element
from numba.cuda.printimpl import print_item
from torch.utils.data import DataLoader
from Linear_Scheduler import *
from prototpes_utils import *
from Data_Proprocesor import *
import collections
import statistics
import math
from collections import defaultdict
from Data_Proprocesor.Data_loading import DataLoading
from Data_Proprocesor.Data_loading import *
from Data_Proprocesor.Episodes_Loader import *
from Encoder import *
from lsfb_dataset import LSFBIsolConfig, LSFBIsolLandmarks
import torch
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
from Encoder.Encoder import VitModel
import torch
import torch.optim as optim
import pytorch_lightning as L
import torchmetrics as TM
import torch.nn as nn
import Scheduler

train_data = LSFBIsolLandmarks(LSFBIsolConfig(
    root="C:/Users/abassoma/Documents/Dataset/Lsfb_dataset/isol",
    split="train",
    n_labels=500,
    sequence_max_length=50
))

test_data = LSFBIsolLandmarks(LSFBIsolConfig(
    root="C:/Users/abassoma/Documents/Dataset/Lsfb_dataset/isol",
    split="test",
    n_labels=500,
    sequence_max_length=50
))

train_l  = DataLoading(train_data , 512)()
test_l = DataLoading(test_data , 512)()

#train_loader  = DataLoading(train_data , 128)()
episodic_trainer = EpisodicDataset(200, 20, train_data, 200)
train_loader = DataLoader(episodic_trainer, batch_sampler=None)
episodic_tester  = EpisodicDataset(200, 20, test_data, 200)
test_loader = DataLoader(episodic_tester, batch_sampler=None)

model = VitModel(80, 150, 8, 2).to(device)



class Module(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = model
    #    self.criterion = nn.CrossEntropyLoss()
    #    num_classes = 500
#        self.val_bal_acc = TM.Accuracy(task="multiclass", num_classes=num_classes, average="macro")
    #    self.val_acc = TM.Accuracy(task='multiclass', num_classes=num_classes)

    def training_step(self, batch, batch_idx):
        #sign, target, mask = batch
        (s_feat, s_target, s_mask, q_feat, q_target, q_mask) = batch
        s_feat = s_feat.squeeze(0)
        s_target = s_target.squeeze(0)
        s_mask = s_mask.squeeze(0)
        q_feat = q_feat.squeeze(0)
        q_target = q_target.squeeze(0)
        q_mask = q_mask.squeeze(0)
        s_feat = s_feat.to(device).to(torch.float32).to(device)
        s_target = s_target.to(device).to(torch.float32).to(device)
        s_mask = s_mask.to(device).to(torch.float32).to(device)
        q_feat = q_feat.to(device).to(torch.float32).to(device)
        q_target = q_target.to(device).to(torch.float32).to(device)
        q_mask = q_mask.to(device).to(torch.float32).to(device)
       # target = target.type(torch.LongTensor)
       # target = target.to(device)
       # mask = mask.to(device).to(torch.float32).to(device)
        feature = self.model(s_feat, s_mask)
        query_feature = self.model(q_feat, q_mask)
        prototypes = compute_prototypes(feature, s_target)
        loss = prototypical_loss(query_feature, q_target, prototypes)
        self.log('train_loss', loss, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
    #    sign, target, mask = batch
    #    sign = sign.to(device).to(torch.float32).to(device)
    #    target = target.type(torch.LongTensor)
    #    target = target.to(device)
    #    mask = mask.to(device).to(torch.float32).to(device)
    #    feature = self.model(sign, mask)
    #    loss = compute_prototypes(feature, target)
     (s_feat, s_target, s_mask, q_feat, q_target, q_mask) = batch
     s_feat = s_feat.squeeze(0)
     s_target = s_target.squeeze(0)
     s_mask = s_mask.squeeze(0)
     q_feat = q_feat.squeeze(0)
     q_target = q_target.squeeze(0)
     q_mask = q_mask.squeeze(0)
     s_feat = s_feat.to(device).to(torch.float32).to(device)
     s_target = s_target.to(device).to(torch.float32).to(device)
     s_mask = s_mask.to(device).to(torch.float32).to(device)
     q_feat = q_feat.to(device).to(torch.float32).to(device)
     q_target = q_target.to(device).to(torch.float32).to(device)
     q_mask = q_mask.to(device).to(torch.float32).to(device)
     feature = self.model(s_feat, s_mask)
     query_feature = self.model(q_feat, q_mask)
     prototypes = compute_prototypes(feature, s_target)
     loss = prototypical_loss(query_feature, q_target, prototypes)
     self.log('val_loss', loss, on_step=True, on_epoch=True)
     return loss


    def  configure_optimizers(self):
            self.optimizer = optim.Adam(self.model.parameters(), lr=0.1)
            scheduler = Linear_Scheduler(self.optimizer)
            return {
                'optimizer': self.optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'interval': 'epoch',
                }
            }

my_module = Module()
trainer = L.Trainer(max_epochs=50)
trainer.fit(
    my_module,
    train_loader,
    test_loader,
)

def dictionnary_retrieval(model, train_loader, test_loader, device):
    features = []
    targets = []
    query_set = []
    query_targets = []
    model.to(device)
    model.eval()
    with torch.no_grad():

        for batch in train_loader:
            sign, target, mask = batch
            sign = sign.to(device).float()
            target = target.long().to(device)
            mask = mask.to(device).float()
            feat = model(sign, mask)
            features.append(feat)
            targets.append(target)
        features = torch.cat(features, dim=0)
        targets = torch.cat(targets, dim=0)

        for batch in test_loader:
            sign, target, mask = batch
            sign = sign.to(device).float()
            target = target.long().to(device)
            mask = mask.to(device).float()
            query = model(sign, mask)
            query_set.append(query)
            query_targets.append(target)
        query_set = torch.cat(query_set, dim=0)
        query_targets = torch.cat(query_targets, dim=0)
        query_dis = torch.cdist(query_set, features)
        nn_indices = torch.argmin(query_dis, dim=1)
        query_pred = targets[nn_indices]
        correct = (query_pred == query_targets).sum().item()
        total = query_targets.size(0)
        accuracy = correct / total

    return accuracy, query_pred


acc, _ = dictionnary_retrieval(model, train_l, test_l, device)
print("the accuracy is: ..................... ", acc)


from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter()
from sklearn.manifold import TSNE
tsne = TSNE(n_components=2, random_state=42, perplexity=30)

def compute_embedding(bk, dataset):
    targets = []
    embeddings = []
    bk.to(device)
    with torch.no_grad():
     for batch in dataset:
         sign, target, mask = batch
         sign = sign.to(device).to(torch.float32).to(device)
         target = target.type(torch.LongTensor)
         target = target.to(device)
         mask = mask.to(device).to(torch.float32).to(device)
         z = bk(sign, mask)
         embeddings.append(z.cpu())
         targets.append(target.cpu())
     targets = torch.cat(targets, dim=0)
     embeddings = torch.cat(embeddings, dim=0)
    return embeddings, targets

import os
features, targets = compute_embedding(model, train_l)

def visualize_embedding(features, targets, log_dir="./embd100"):
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    embeddings =  features.numpy()
    targets = targets.numpy()
    ed_embeddings = tsne.fit_transform(embeddings)
    writer.add_embedding(
        ed_embeddings,
        metadata=targets,
        tag= 'embeddings_2d'
    )
    writer.close()
    return ed_embeddings

model.eval().to(device)
em, tar = compute_embedding(model, train_l)
em2d = visualize_embedding(em, tar, log_dir="./supervised_train14")

emt, tart = compute_embedding(model, test_l)
emtd = visualize_embedding(emt, tart, log_dir="./supervised_test14")


import pytorch_lightning as L
class Module(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = model
        self.criterion_predict = nn.CrossEntropyLoss()
        self.criterion = nn.CrossEntropyLoss()
        num_classes = 500
        self.train_bal_acc = TM.Accuracy(task="multiclass", num_classes=num_classes, average="macro")
        self.val_bal_acc = TM.Accuracy(task="multiclass", num_classes=num_classes, average="macro")
        self.train_acc = TM.Accuracy(task='multiclass', num_classes=num_classes)
        self.val_acc = TM.Accuracy(task='multiclass', num_classes=num_classes)
        # self.val_recall = TM.Recall(task='multiclass', num_classes=num_classes)

    def training_step(self, batch, batch_idx):
        sign, target, mask = batch
        sign = sign.to(device).to(torch.float32).to(device)
        target = target.type(torch.LongTensor)
        target = target.to(device)
        mask = mask.to(device).to(torch.float32).to(device)
        logits = self.model(sign, mask)
        loss = self.criterion(logits, target)
        preds = torch.argmax(logits, dim=-1)
        self.train_acc(preds, target)
        self.train_bal_acc(preds, target)
        self.log('train_loss', loss, on_step=True, on_epoch=True)
        self.log('train_bal_acc', self.train_bal_acc, on_step=True, on_epoch=True)
        self.log('train_acc', self.train_acc, on_step=True, on_epoch=True)
        current_lr = self.optimizer.param_groups[0]['lr']
        print("the learning rate ", current_lr)
        return loss

    def validation_step(self, batch, batch_idx):
        sign, target, mask = batch
        sign = sign.to(torch.float32).to(device)
        target = target.type(torch.LongTensor)
        target = target.to(device)
        mask = mask.to(torch.float32).to(device)
        logits = self.model(sign, mask)
        loss = self.criterion(logits, target)
        preds = torch.argmax(logits, dim=-1)
        self.val_acc(preds, target)
        self.val_bal_acc(preds, target)
        # self.val_recall(preds, targets)
        self.log('val_loss', loss, on_step=True, on_epoch=True)
        self.log('val_acc', self.val_acc, on_step=True, on_epoch=True)
        self.log("val_bal_acc", self.val_bal_acc, on_step=True, on_epoch=True, prog_bar=True)

    def configure_optimizers(self):
        # Créez l'optimiseur
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.1)
        scheduler = Linear_Scheduler(self.optimizer)
        return {
            'optimizer': self.optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
            }
        }
#  0.06832, 272

