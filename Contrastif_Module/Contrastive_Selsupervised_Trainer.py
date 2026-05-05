import torch
import torch.optim as optim
import torch.nn.functional as F
import torch.nn as nn
from Self_supervised_Methods import *
import pytorch_lightning as pl
import lightly
from Trainer import *
import torchmetrics as TM
from Trainer.Linear_Scheduler import Linear_Scheduler
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
from lightly.loss import NTXentLoss


class ContrastiveTrainer(pl.LightningModule):

    def __init__(self, encoder, projection_head, prediction_head, method):
        super().__init__()
        self.projection_head = projection_head
        self.prediction_head = prediction_head
        self.model = SelfSupervisedMethods(encoder, projection_head)
        match method:
            case "simclr":
                self.criterion = NTXentLoss()
            case "slfpn":
                self.criterion = nn.MSELoss()

    def generated_positive_pairs(self, x):
        x1, x2 = apply_augmentation(x)
        return x1, x2

    def shared_training_step(self, batch, batch_idx):
        sign, target, mask = batch
        sign = sign.to(device).to(torch.float32).to(device)
        target = target.type(torch.LongTensor)
        target = target.to(device)
        mask = mask.to(device).to(torch.float32).to(device)
        sign1, sign2 = self.generated_positive_pairs(sign)
        feature_1 = self.model(sign1, mask)
        feature_2 = self.model(sign2, mask)
        z1 = self.projection_head(feature_1)
        z2 = self.projection_head(feature_2)
        return z1,z2

    def training_step(self, batch, batch_idx):
        z1, z2 = self.shared_training_step(batch, batch_idx)

        match self.method:
          case "simclr":
            loss = self.criterion(z1, z2)
          case "slfpn":
              f, k, m = batch
              z = self.model(f, m)
              z_or = self.prediction_head(z)
              loss_1 = self.criterion(z1, z2)
              loss_2 = self.criterion(z2, z)
              loss_3 = self.criterion(z1.detach(), z_or)
              loss = loss_1 + loss_2 + loss_3
        self.log('train_loss', loss, on_step=True, on_epoch=True)
        print("the learnin rate is", self.optimizer.param_groups[0]['lr'])

    def configure_optimizers(self):
        self.optimizer = optim.Adam(self.parameters(), lr=1e-3)
        scheduler = Linear_Scheduler(self.optimizer)
        return {
            'optimizer': self.optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
            }
        }


ConTrainer = ContrastiveTrainer()
trainer = pl.Trainer(max_epochs=10)














#approche_contrastive, loss,