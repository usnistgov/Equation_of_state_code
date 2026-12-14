# NIST-developed software is provided by NIST as a public service. You may use, copy and distribute copies of the software in any medium, provided that you keep intact this entire notice. You may improve, modify and create derivative works of the software or any portion of the software, and you may copy and distribute such modifications or works. Modified works should carry a notice stating that you changed the software and should note the date and nature of any such change. Please explicitly acknowledge the National Institute of Standards and Technology as the source of the software.

# NIST-developed software is expressly provided "AS IS." NIST MAKES NO WARRANTY OF ANY KIND, EXPRESS, IMPLIED, IN FACT OR ARISING BY OPERATION OF LAW, INCLUDING, WITHOUT LIMITATION, THE IMPLIED WARRANTY OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, NON-INFRINGEMENT AND DATA ACCURACY. NIST NEITHER REPRESENTS NOR WARRANTS THAT THE OPERATION OF THE SOFTWARE WILL BE UNINTERRUPTED OR ERROR-FREE, OR THAT ANY DEFECTS WILL BE CORRECTED. NIST DOES NOT WARRANT OR MAKE ANY REPRESENTATIONS REGARDING THE USE OF THE SOFTWARE OR THE RESULTS THEREOF, INCLUDING BUT NOT LIMITED TO THE CORRECTNESS, ACCURACY, RELIABILITY, OR USEFULNESS OF THE SOFTWARE.

# You are solely responsible for determining the appropriateness of using and distributing the software and you assume all risks associated with its use, including but not limited to the risks and costs of program errors, compliance with applicable laws, damage to or loss of data, programs or equipment, and the unavailability or interruption of operation. This software is not intended to be used in any situation where a failure could cause risk of injury or damage to property. The software developed by NIST employees is not subject to copyright protection within the United States.

import torch
from config import args
from resnet_linear import ResNet18
from resnet_2 import ResNet2
from datareader import ImageDataset
from trainer import Trainer
import random
import os
import unet_dataset
import vle_dataset
import albumentations.pytorch
import numpy as np

def main():

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)
    features_out = args.features_out
    transfer_model = args.transfer_model
    model = ResNet2(2).to(device=device)
    checkpoint = torch.load(transfer_model)
    model.load_state_dict(checkpoint['model_state'])
    alpha1 = checkpoint['alpha1']
    alpha2 = checkpoint['alpha2']
    alpha3 = checkpoint['alpha3']
    alpha4 = checkpoint['alpha4']
    alpha5 = checkpoint['alpha5']
    alpha6 = checkpoint['alpha6']
    alpha7 = checkpoint['alpha7']
    alpha7 = 1.0e6
    alpha8 = 1.0

    print('loaded model')
    print(args.image_path)
    image_path = args.image_path
    mask_path = args.target_path
    model_name = args.model_name
    print('model name',model_name)
    pcrit = args.pcrit
    vcrit = args.vcrit
    tcrit = args.tcrit
    R = args.R
    wt1 = args.wt1
    wt2 = args.wt2
    wt3 = args.wt3
    wt4 = args.wt4
    train_mode = args.train_mode
    train_data = args.train_data
    trainum = args.trainum
    train_batch_size = args.train_batch_size
    test_batch_size = args.test_batch_size
    vle_data = args.vle_data

    # define the datasets
    pin_dataloader_memory = True
    num_workers = 1

    # create the image lists
    v1 = []
    cnt = 0
    cc = 0
    nn = trainum
    for i in range(0,nn):
        v1.append(i)
        cc += 1
    nlines = cc
    nums = [0]*nn
    for n in range(0,cc):
        nums[n] = n
    random.shuffle(nums)

    ilist2 = []
    for n in range(0,nlines):
        next = nums[n]
        ilist2.append(nums[next])
    ilist3 = []
    for n in range(0,3814):
        ilist3.append(n)

    val_fraction = args.val_fraction
    train_fraction = 1.0 - val_fraction
    idx = int(train_fraction * len(v1))
    train_img_files = ilist2[0:idx]
    test_img_files = ilist2[idx:]
    train_dataset = unet_dataset.UnetDataset(train_data, image_path, mask_path, train_img_files)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=train_batch_size, num_workers=num_workers, pin_memory=pin_dataloader_memory, drop_last=True)

    val_dataset = unet_dataset.UnetDataset(train_data, image_path, mask_path, test_img_files)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=test_batch_size, num_workers=num_workers, pin_memory=pin_dataloader_memory, drop_last=True)

    vle_batch_size = 32
    vle_data = vle_dataset.VLEDataset(vle_data, ilist3)
    vle_loader = torch.utils.data.DataLoader(vle_data, batch_size=vle_batch_size, num_workers=num_workers, pin_memory=pin_dataloader_memory, drop_last=True)

    output_filepath = args.output_filepath
    learning_rate = args.learning_rate
    test_every = args.test_every
    trainer = Trainer(model, model_name, train_dataset, train_loader, val_loader, vle_loader, train_batch_size, pcrit, vcrit, tcrit, R, alpha1, alpha2, alpha3, alpha4, alpha5, alpha6, alpha7, alpha8, train_mode, learning_rate, output_filepath, test_every, device, wandb_log=True)
    trainer.train_model()

if __name__ == '__main__':
    main()
