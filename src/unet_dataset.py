# NIST-developed software is provided by NIST as a public service. You may use, copy and distribute copies of the software in any medium, provided that you keep intact this entire notice. You may improve, modify and create derivative works of the software or any portion of the software, and you may copy and distribute such modifications or works. Modified works should carry a notice stating that you changed the software and should note the date and nature of any such change. Please explicitly acknowledge the National Institute of Standards and Technology as the source of the software.

# NIST-developed software is expressly provided "AS IS." NIST MAKES NO WARRANTY OF ANY KIND, EXPRESS, IMPLIED, IN FACT OR ARISING BY OPERATION OF LAW, INCLUDING, WITHOUT LIMITATION, THE IMPLIED WARRANTY OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, NON-INFRINGEMENT AND DATA ACCURACY. NIST NEITHER REPRESENTS NOR WARRANTS THAT THE OPERATION OF THE SOFTWARE WILL BE UNINTERRUPTED OR ERROR-FREE, OR THAT ANY DEFECTS WILL BE CORRECTED. NIST DOES NOT WARRANT OR MAKE ANY REPRESENTATIONS REGARDING THE USE OF THE SOFTWARE OR THE RESULTS THEREOF, INCLUDING BUT NOT LIMITED TO THE CORRECTNESS, ACCURACY, RELIABILITY, OR USEFULNESS OF THE SOFTWARE.

# You are solely responsible for determining the appropriateness of using and distributing the software and you assume all risks associated with its use, including but not limited to the risks and costs of program errors, compliance with applicable laws, damage to or loss of data, programs or equipment, and the unavailability or interruption of operation. This software is not intended to be used in any situation where a failure could cause risk of injury or damage to property. The software developed by NIST employees is not subject to copyright protection within the United States.

import os
import numpy as np
import skimage.io
import skimage.transform
import scipy
import scipy.ndimage
import scipy.signal

import torch
import torch.utils.data
from tifffile import imread
import random

class UnetDataset(torch.utils.data.Dataset):

    def __init__(self, train_data, image_folder, mask_folder, img_list):

        self.shuffle = True
        self.nb_classes = 1
        self.img_list = img_list

        self.keys_flat = list()
        self.keys = list()
        self.keys.append(list())
        self.next_key = 0
        self.dmean = 0.0
        nlist = len(img_list)
        self.image_size = [3]
        self.image_set = np.zeros(shape=(nlist,2),dtype=np.float64)
        self.mask_set = np.zeros(shape=(nlist,7),dtype=np.float64)
        self.wt_set = np.zeros(shape=(nlist,1),dtype=np.float64)
        self.error_set = np.zeros(shape=(nlist,1),dtype=np.float64)
        self.boundary_set = np.zeros(shape=(nlist,1),dtype=np.float64)
        self.image2 = np.zeros(shape=(2),dtype=np.float64)
        self.image3 = np.zeros(shape=(2),dtype=np.float64)
        fname = train_data
        lines = [line.strip() for line in open(fname) if line.strip()]
        nlines = len(lines)
        cc = 0

        self.xdata = np.zeros(shape=(10,nlines),dtype=np.float64) # pr,vr,tr,dadv,dadt,ur,daodt,wt
        self.wdata = np.zeros(shape=(nlines),dtype=np.float64)
        row = 0
        for line in range(0,nlines):
            l2 = lines[line].replace(',',' ')
            l2 = l2.replace('[',' ')
            l2 = l2.replace(']',' ')
            ss = l2.split()
            for j in range(0,10):
                self.xdata[j,row] = np.float64(ss[j])
            tr = self.xdata[2,row]
            self.wdata[row] = self.xdata[9,row]
            row += 1

        for j in range(0,row):
            self.xdata[3,j] = self.xdata[3,j]/1.0
            self.xdata[4,j] = self.xdata[4,j]/10.0

        cb = 0
        for r in range(0,nlist):
            self.image_set[r,0:1] = self.xdata[1,img_list[r]] # vr
            self.image_set[r,1:2] = self.xdata[2,img_list[r]] # tr
            self.mask_set[r,0:1] = self.xdata[3,img_list[r]] # dadv
            self.mask_set[r,1:2] = self.xdata[4,img_list[r]] # dadt
            self.mask_set[r,2:3] = self.xdata[0,img_list[r]] # pr
            self.mask_set[r,3:4] = self.xdata[5,img_list[r]] # ur
            self.mask_set[r,4:5] = self.xdata[6,img_list[r]] # u0
            self.mask_set[r,5:6] = self.xdata[7,img_list[r]] # w2rt
            self.mask_set[r,6:7] = self.xdata[8,img_list[r]] # da0dtt

            self.wt_set[r,0:1] = self.wdata[img_list[r]]
            self.boundary_set[r,0:1] = 0.0
            tr = self.xdata[2,img_list[r]]
            vr = self.xdata[1,img_list[r]]
            pr = self.xdata[0,img_list[r]]
            wt = self.xdata[9,img_list[r]]
            if (1.0-tr) <= 0.03:
                self.boundary_set[r,0:1] = 1.0
                cb += 1

            self.keys_flat.append(r)
        random.shuffle(self.keys_flat)

    def get_image_count(self):
        # tie epoch size to the number of images
        return int(len(self.keys_flat))

    def get_image_size(self):
        return self.image_size

    def get_image_tensor_shape(self):
        return [self.image_size[0], self.image_size[1], self.image_size[2]]

    def get_label_tensor_shape(self):
        return [self.image_size[0], self.image_size[1]]

    def get_number_classes(self):
        return self.number_classes

    def get_image_shape(self):
        return self.image_size

    def __len__(self):
        return len(self.keys_flat)

    @staticmethod
    def format_image(x):
        x = np.transpose(x, [2, 0, 1])
        return x

    @staticmethod
    def zscore_normalize(x):
        x = x.astype(np.float32)

        std = np.std(x)
        mv = np.mean(x)
        if std <= 1.0:
            x = (x - mv)
        else:
            x = (x - mv) / std
        return x

    def __get_next_key(self):
        if self.shuffle:
            fn = self.keys_flat[self.next_key]
            self.next_key += 1
            if self.next_key == len(self.img_list):
                random.shuffle(self.keys_flat)
                self.next_key = 0
        else:  # no shuffle
            fn = self.keys_flat[self.key_idx]
            self.key_idx += self.nb_workers
            self.key_idx = self.key_idx % len(self.keys_flat)

        return fn

    def __getitem__(self, index):
        fn = self.__get_next_key()
        I = self.image_set[fn,:] # [v,t]

        M = self.mask_set[fn,:] # p
        W = self.wt_set[fn,:]
        B = self.boundary_set[fn,:]
        tr = I[1]
        self.boundary_set[fn,:] = 5e-5 * 10.0**(-30.0*(tr-1.0)**2.0)
        B = self.boundary_set[fn,:]

        I = I.astype(np.float64)
        M = M.astype(np.float64)
        W = W.astype(np.float64)
        B = B.astype(np.float64)
        I = torch.Tensor(I)
        M = torch.Tensor(M)
        W = torch.Tensor(W)
        B = torch.Tensor(B)
        torch.set_printoptions(precision=10)
        return I, M, W, B
