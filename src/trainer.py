# NIST-developed software is provided by NIST as a public service. You may use, copy and distribute copies of the software in any medium, provided that you keep intact this entire notice. You may improve, modify and create derivative works of the software or any portion of the software, and you may copy and distribute such modifications or works. Modified works should carry a notice stating that you changed the software and should note the date and nature of any such change. Please explicitly acknowledge the National Institute of Standards and Technology as the source of the software.

# NIST-developed software is expressly provided "AS IS." NIST MAKES NO WARRANTY OF ANY KIND, EXPRESS, IMPLIED, IN FACT OR ARISING BY OPERATION OF LAW, INCLUDING, WITHOUT LIMITATION, THE IMPLIED WARRANTY OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, NON-INFRINGEMENT AND DATA ACCURACY. NIST NEITHER REPRESENTS NOR WARRANTS THAT THE OPERATION OF THE SOFTWARE WILL BE UNINTERRUPTED OR ERROR-FREE, OR THAT ANY DEFECTS WILL BE CORRECTED. NIST DOES NOT WARRANT OR MAKE ANY REPRESENTATIONS REGARDING THE USE OF THE SOFTWARE OR THE RESULTS THEREOF, INCLUDING BUT NOT LIMITED TO THE CORRECTNESS, ACCURACY, RELIABILITY, OR USEFULNESS OF THE SOFTWARE.

# You are solely responsible for determining the appropriateness of using and distributing the software and you assume all risks associated with its use, including but not limited to the risks and costs of program errors, compliance with applicable laws, damage to or loss of data, programs or equipment, and the unavailability or interruption of operation. This software is not intended to be used in any situation where a failure could cause risk of injury or damage to property. The software developed by NIST employees is not subject to copyright protection within the United States.

import torch, time
from config import args
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import os
import numpy as np
from skimage.transform import radon, rescale
import copy
from tifffile import imread
import math
from unet_dataset import UnetDataset
from torch.func import functional_call, jacrev, vmap

class MultiTaskLossWrapper(nn.Module):
    def __init__(self, initial_weights):
        super(MultiTaskLossWrapper, self).__init__()
        weights = torch.tensor(initial_weights, dtype=torch.float32)
        log_vars = -torch.log(weights)
        self.log_vars = nn.Parameter(log_vars)

    def forward(self, losses):
        total_loss = 0
        for i, loss in enumerate(losses):
            precision = torch.exp(-self.log_vars[i])
            total_loss += precision * loss + self.log_vars[i]

        return total_loss

class Trainer:

    def __init__(self, model, model_name, train_dataset, train_loader, val_loader, batch_size, pcrit, vcrit, tcrit, R, deltav, c1, c2, c3, c4, c5, train_mode, learning_rate, output_filepath, test_every, device, wandb_log=False):

        self.model = model
        self.model_name = model_name
        self.train_dl = train_loader
        self.val_dl = val_loader
        self.batch_size = batch_size
        self.pcrit = pcrit
        self.vcrit = vcrit
        self.tcrit = tcrit
        self.R = R
        self.deltav = deltav
        self.train_mode = train_mode

        self.device = device
        self.wandb_log = False
        self.learning_rate = learning_rate

        self.loss_fn = torch.nn.MSELoss(reduction='none')
        # ---------------------------------------------------------
        # THE MAGIC: Create TWO trainable physics constants
        # ---------------------------------------------------------
        self.alpha1 = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64, device=device))
        self.alpha2 = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64, device=device))
        self.alpha3 = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64, device=device))
        self.optimal_state = None
        self.optimal_alpha1 = 0.0
        self.optimal_alpha2 = 0.0
        self.optimal_alpha3 = 0.0

        initial_weights = [c1, c2, c3, c4, c5]
        self.loss_balancer = MultiTaskLossWrapper(initial_weights)
        with torch.no_grad():
            print(f"Starting Multipliers: {torch.exp(-self.loss_balancer.log_vars)}")

        self.optimizer = torch.optim.Adam([
            {'params': model.parameters()},
            {'params': self.loss_balancer.parameters(), 'lr': 0.001} # Sometimes a separate LR helps
        ], lr=1e-3)

        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=args.lr_decay)
        self.epoch_losses = []
        self.output_filepath = output_filepath

        self.test_every = test_every
        self.batch_test = np.zeros(shape=(batch_size,1))

        # Logging
        if self.wandb_log:
            wandb.init(
                project= 'FCDenseNet',
                name=args.run_name,
                save_code=True
                )

        self.perc = np.zeros(shape=(row))
        self.pert = np.zeros(shape=(row))
        self.perw = np.zeros(shape=(row))

    def init_dataloaders(self):
        '''
        Input is sequentially arranged data.
        This function shuffles the dataset, then does a random split, then creates the dataloaders.
        '''
        # Split dataset into train and test after a random shuffle
        self.train_dataset_size = int(len(self.dataset)*args.dataset_split)
        self.test_dataset_size = len(self.dataset)-self.train_dataset_size
        print('numbers',self.train_dataset_size,self.test_dataset_size)
        train_dataset, test_dataset = random_split(self.dataset, [self.train_dataset_size, self.test_dataset_size])

        # Define the loaders
        self.train_loader = DataLoader(dataset=train_dataset, batch_size=args.train_batch_size, shuffle=True)
        self.test_loader = DataLoader(dataset=test_dataset, batch_size=args.test_batch_size, shuffle=False)

    def train_loop(self, epoch):
        '''
        Trains for one epoch
        '''
        self.model.train()
        if self.train_mode < 1:
            self.model.eval()
        if epoch == 0:
            self.model.eval()
            self.optimizer.zero_grad()
        num_batches, _ = self.get_num_batches()
        total_loss = 0
        steps = 0

        for batch, (batch_images, batch_targets, wts, bnd) in enumerate(self.train_dl):
            batch_images = batch_images.to(self.device)
            batch_images.requires_grad_(True)
            batch_targets = batch_targets.to(self.device)
            wts = wts.to(self.device)
            bnd = bnd.to(self.device)
            dadv_pred = self.model(batch_images)

            jacobians = []
            for i in range(2):
                grad_outputs = torch.zeros_like(dadv_pred)
                grad_outputs[:, i] = 1.0

                grad = torch.autograd.grad(
                outputs=dadv_pred,
                inputs=batch_images,
                grad_outputs=grad_outputs,
                retain_graph=True,
                create_graph=True
                )[0]

                jacobians.append(grad.unsqueeze(1))

            jacobian = torch.cat(jacobians, dim=1)

            vr = batch_images[:,0:1].to(self.device)
            tr = batch_images[:,1:2].to(self.device)
            dadv = batch_targets[:,0:1].to(self.device)
            dadt = batch_targets[:,1:2].to(self.device)
            pr = batch_targets[:,2:3].to(self.device)
            ur = batch_targets[:,3:4].to(self.device)
            u0 = batch_targets[:,4:5].to(self.device)
            w2rt = batch_targets[:,5:6].to(self.device)
            da0dtt = batch_targets[:,6:7].to(self.device)

            # the first loss is dadv difference
            loss = self.loss_fn(dadv, dadv_pred[:,0:1])
            loss = torch.mul(loss,wts)
            loss = loss.mean()

            # 4th loss is pressure
            vr2 = torch.mul(vr,vr)
            vr2t = torch.divide(vr2,tr)
            term1 = torch.mul(vr2t,dadv_pred[:,0:1]*1.0)
            term2 = torch.mul(vr2t,dadv*1.0)
            loss4 = self.loss_fn(term1, term2)
            loss4 = torch.mul(loss4,wts)
            loss4 = loss4.mean()

            loss6 = self.loss_fn(dadt, dadv_pred[:,1:2])
            loss6 = torch.mul(loss6,wts)
            loss6 = loss6.mean()

            urnew = u0 + torch.mul(tr, 10.0*dadv_pred[:,1:2])
            loss7 = self.loss_fn(ur, urnew)
            loss7 = torch.mul(loss7,wts)
            loss7 = loss7.mean()

            # loss term for speed of sound
            d1d1 = jacobian[:,0:1,0:1].view(self.batch_size,1)*1.0
            d1d2 = jacobian[:,0:1,1:2].view(self.batch_size,1)*1.0
            d2d2 = jacobian[:,1:2,1:2].view(self.batch_size,1)*10.0
            vrvr = torch.mul(vr,tr)
            vrtr = torch.mul(vr,tr)
            trtr = torch.mul(tr,tr)
            term1 = 1.0 + 2.0*torch.mul(vr,dadv_pred[:,0:1]*1.0) + torch.mul(vrvr,d1d1)
            term2 = 1.0 + torch.mul(vr,dadv_pred[:,0:1]*1.0) - torch.mul(vrtr,d1d2)
            term2 = torch.mul(term2,term2)
            term3 = da0dtt + d2d2 # d2ar/dtdt
            term3 = torch.mul(trtr,term3)
            neww2 = term1 - torch.divide(term2,term3)
            loss8 = self.loss_fn(w2rt, neww2)
            loss8 = torch.mul(loss8,wts)
            loss8 = loss8.mean()


            loss = self.loss_balancer([loss, loss6, loss4, loss5, loss8])

            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
            total_loss += loss.item()
            steps += 1
            if steps == 200:
                break

        epoch_loss = total_loss/num_batches
        self.scheduler.step()
        return epoch_loss


    def train_model(self):
        '''
        Trains for all epochs.
        '''
        self.model.train()
        if self.train_mode < 1:
            self.model.eval()
        self.optimizer.param_groups[0]['lr'] = (self.learning_rate / 10.0)
        best_val_loss_epoch = 0
        avg_train_loss = 0
        loss_collect = []
        lossavg_collect = []
        lowest_test_loss = 100000000.0
        validation_losses = []
        epoch = 0
        steps = 0
        done = False
        best_model = self.model
        early_stopping_epoch_count = 5000
        steps = 0
        while not done:
            if epoch == 1:
                self.optimizer.param_groups[0]['lr'] = self.learning_rate
            times = time.time()
            loss = self.train_loop(epoch)
            train_epoch_time = int(time.time()-times)
            steps += 1
            if steps == 5:
                lss = self.test_loop(epoch)
                validation_losses.append(lss)
                steps = 0
                lss4 = lss2 + lss3
                if lss < lowest_test_loss:
                    lowest_test_loss = lss
                    best_val_loss_epoch = epoch
                    optimal_state = self.model.state_dict()
                    optimal_alpha1 = self.alpha1.item()
                    optimal_alpha2 = self.alpha2.item()
                    optimal_alpha3 = self.alpha3.item()
                    with torch.no_grad():
                        current_multipliers = torch.exp(-self.loss_balancer.log_vars).cpu().numpy()
                        torch.save({
                            'model_state': optimal_state,
                            'alpha1': current_multipliers[0].item(),
                            'alpha2': current_multipliers[1].item(),
                            'alpha3': current_multipliers[2].item(),
                            'alpha4': current_multipliers[3].item(),
                            'alpha5': current_multipliers[4].item()
                        }, self.model_name)


            if epoch >= (best_val_loss_epoch + early_stopping_epoch_count):
                print('Exiting training loop due to early stopping criterion')
                done = True

            if not done:
                epoch += 1

    def test_loop(self, epoch):
        self.model.eval()
        _, num_batches= self.get_num_batches()
        total_loss = 0
        cc = 0
        with torch.set_grad_enabled(True):
            for _, (batch_images, batch_targets, wts, bnd) in enumerate(self.val_dl):
                batch_images = batch_images.to(self.device)
                batch_images.requires_grad_(True)
                batch_targets = batch_targets.to(self.device)
                wts = wts.to(self.device)
                bnd = bnd.to(self.device)
                dadv_pred = self.model(batch_images)

                vr = batch_images[:,0:1].to(self.device)
                tr = batch_images[:,1:2].to(self.device)
                dadv = batch_targets[:,0:1].to(self.device)
                dadt = batch_targets[:,1:2].to(self.device)
                pr = batch_targets[:,2:3].to(self.device)
                ur = batch_targets[:,3:4].to(self.device)
                u0 = batch_targets[:,4:5].to(self.device)
                w2rt = batch_targets[:,5:6].to(self.device)
                da0dtt = batch_targets[:,6:7].to(self.device)

                # the first loss is dadv difference
                loss = self.loss_fn(dadv, dadv_pred[:,0:1])
                loss = torch.mul(loss,wts)
                loss = loss.mean()

                vr2 = torch.mul(vr,vr)
                vr2t = torch.divide(vr2,tr)
                term1 = torch.mul(vr2t,dadv_pred[:,0:1]*1.0)
                term2 = torch.mul(vr2t,dadv*1.0)
                vrt = torch.divide(vr,tr)
                loss4 = self.loss_fn(term1, term2)
                loss4 = torch.mul(loss4,wts)
                loss4 = loss4.mean()

                loss6 = self.loss_fn(dadt, dadv_pred[:,1:2])
                loss6 = torch.mul(loss6,wts)
                loss6 = loss6.mean()

                urnew = u0 + torch.mul(tr,dadv_pred[:,1:2]*10.0)
                loss7 = self.loss_fn(ur, urnew)
                loss7 = torch.mul(loss7,wts)
                loss7 = loss7.mean()
                loss = loss + loss6

                total_loss += loss.item()
                cc += 1
        epoch_loss = total_loss/float(cc)
        return epoch_loss

    def save_model(self, epoch, loss, path):
        save_dict = {
            "epoch": epoch,
            "loss": loss,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict()
        }
        torch.save(save_dict, path)

    def get_loaders(self):
        return self.train_loader, self.test_loader

    def get_dataset_size(self):
        return len(self.dataset)

    def get_dataset_split_sizes(self):
        return (self.train_dataset_size, self.test_dataset_size)

    def get_num_batches(self):
        return (len(self.train_dl), len(self.val_dl))
