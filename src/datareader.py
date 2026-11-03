# NIST-developed software is provided by NIST as a public service. You may use, copy and distribute copies of the software in any medium, provided that you keep intact this entire notice. You may improve, modify and create derivative works of the software or any portion of the software, and you may copy and distribute such modifications or works. Modified works should carry a notice stating that you changed the software and should note the date and nature of any such change. Please explicitly acknowledge the National Institute of Standards and Technology as the source of the software.

# NIST-developed software is expressly provided "AS IS." NIST MAKES NO WARRANTY OF ANY KIND, EXPRESS, IMPLIED, IN FACT OR ARISING BY OPERATION OF LAW, INCLUDING, WITHOUT LIMITATION, THE IMPLIED WARRANTY OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, NON-INFRINGEMENT AND DATA ACCURACY. NIST NEITHER REPRESENTS NOR WARRANTS THAT THE OPERATION OF THE SOFTWARE WILL BE UNINTERRUPTED OR ERROR-FREE, OR THAT ANY DEFECTS WILL BE CORRECTED. NIST DOES NOT WARRANT OR MAKE ANY REPRESENTATIONS REGARDING THE USE OF THE SOFTWARE OR THE RESULTS THEREOF, INCLUDING BUT NOT LIMITED TO THE CORRECTNESS, ACCURACY, RELIABILITY, OR USEFULNESS OF THE SOFTWARE.

# You are solely responsible for determining the appropriateness of using and distributing the software and you assume all risks associated with its use, including but not limited to the risks and costs of program errors, compliance with applicable laws, damage to or loss of data, programs or equipment, and the unavailability or interruption of operation. This software is not intended to be used in any situation where a failure could cause risk of injury or damage to property. The software developed by NIST employees is not subject to copyright protection within the United States.

'''
Main classes that deal with reading data from folder and creating dataloaders
'''

from PIL import Image
import os, re, glob, shutil
import pandas as pd
import torchvision.transforms as transforms
from torch.utils.data import Dataset
from skimage.transform import radon, rescale
import albumentations as A
from tifffile import imread
from tifffile import imwrite
import numpy as np
import torch

class ImageDataset(Dataset):
    '''
    Assumes that images exist in a folder labelled 'imagex.tif'; where x is an integer.
    Assumes that images are sequentially labeled, starting from 1, i.e., image1, image2, etc.
    If not, use preprocess() to copy data

    '''

    @staticmethod
    def preprocess(orig_folder, new_folder, copy_upto='all'):
        '''
        Copies original images which are not named sequentially to a new folder where they are renamed sequentially
        '''

        image_names = []
        rename_log = []

        # Get a sorted list of image names
        image_names = ImageDataset.get_image_names_from_folder(orig_folder)

        if not os.path.exists(new_folder): os.mkdir(new_folder)

        image_count = ImageDataset.get_num_images_in_folder(orig_folder)
        if copy_upto == 'all':
            pass
        elif isinstance(copy_upto, int):
            assert copy_upto < image_count, f"copy_upto must be less than total number of images ({image_count}) in {orig_folder}"
            image_names = image_names[:copy_upto]
        else: raise TypeError(f"Expected int or 'all' for 'copy_upto' but got {type(copy_upto).__name__}")


        # Rename and copy in a new folder
        for index, (_, old_filename) in enumerate(image_names, start=1):
            old_path = os.path.join(orig_folder, old_filename)
            new_filename = f"image{index}.tif"
            new_path = os.path.join(new_folder, new_filename)
            shutil.copy2(old_path, new_path)
            rename_log.append({"Old Filename": old_filename, "New Filename": new_filename})

        # Save old and new names to file for later reference if needed.
        df = pd.DataFrame(rename_log)
        df.to_csv('../adele/rename_logs.csv', index=False)

    @staticmethod
    def get_num_images_in_folder(folder):
        return len(glob.glob(f"{folder}/*.tif"))

    @staticmethod
    def get_image_names_from_folder(folder):

        name_pattern = re.compile(r"image(\d+)\.tif")
        image_names_list = []

        for filename in os.listdir(folder):
            pattern_match = name_pattern.match(filename)
            if pattern_match:
                image_names_list.append((int(pattern_match.group(1)), filename))

        return image_names_list


    def __init__(self, image_folder, target_folder):
        super().__init__()

        self.image_folder = image_folder
        self.target_folder = target_folder


    def __len__(self):
        return ImageDataset.get_num_images_in_folder(self.image_folder)

    def __getitem__(self, idx):

        image_path = os.path.join(self.image_folder, f'image{idx}.tif')
        target_path = os.path.join(self.target_folder, f'image{idx}.tif')

        image = imread(image_path)
        target = imread(target_path)
        image = image.reshape((1,image.shape[0],image.shape[1]))
        target = target.reshape((1,target.shape[0],target.shape[1]))
        image = torch.from_numpy(image)
        target = torch.from_numpy(target)

        return image, target
