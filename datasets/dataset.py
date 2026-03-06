import random
import numpy as np
import cv2
import os

from torch.utils.data import Dataset

import albumentations as A
from albumentations.pytorch import ToTensorV2

class FakeDataset(Dataset):
    def sampling(self, distribution, n_max):
        if self.n_c_samples is None:
            self.n_c_samples = n_max

        for label_str in distribution:
            list = distribution[label_str]
            n_list = len(list)

            if (n_list >= self.n_c_samples):
                # undersampling
                picked = random.sample(list, self.n_c_samples)
            else:
                # oversampling
                for _ in range(self.n_c_samples // n_list):
                    for i in list:
                        (input_image_path, mask_image_path,edge_image_path) = i
                        self.input_image_paths.append(input_image_path)
                        self.mask_image_paths.append(mask_image_path)
                        self.edge_image_paths.append(edge_image_path)
                        self.labels.append(int(label_str))

                picked = random.sample(list, self.n_c_samples % n_list)

            # for picked
            for p in picked:
                (input_image_path, mask_image_path,edge_image_path) = p
                self.input_image_paths.append(input_image_path)
                self.mask_image_paths.append(mask_image_path)
                self.edge_image_paths.append(edge_image_path)
                self.labels.append(int(label_str))

        return

    def __init__(self, global_rank, paths_file, image_size, id, n_c_samples = None, val = False):
        self.image_size = image_size

        self.n_c_samples = n_c_samples

        self.val = val

        self.input_image_paths = []
        self.mask_image_paths = []
        self.edge_image_paths = []
        self.labels = []
        
        slurm_tmpdir = os.environ.get('SLURM_TMPDIR')
        assert slurm_tmpdir is not None

        distribution = dict()
        n_max = 0

        with open(paths_file, 'r') as f:
            lines = f.readlines()
            for l in lines:
                parts = l.rstrip().split(' ')
                input_image_path = parts[0] if parts[0][0] == '/' else  slurm_tmpdir + '/' + parts[0]
                mask_image_path = parts[1] if parts[1] == 'None' or parts[1][0] == '/' else slurm_tmpdir + '/' + parts[1]
                edge_image_path = parts[2] if parts[2] == 'None' or parts[2][0] == '/' else slurm_tmpdir + '/' + parts[2]
                label_str = parts[3]

                # add to distribution
                if (label_str not in distribution):
                    distribution[label_str] = [(input_image_path, mask_image_path,edge_image_path)]
                else:
                    distribution[label_str].append((input_image_path, mask_image_path,edge_image_path))

                if (len(distribution[label_str]) > n_max):
                    n_max = len(distribution[label_str])

        self.sampling(distribution, n_max)

        # ----------
        #  TODO: Transforms for data augmentation (more augmentations should be added)
        # ----------
        self.transform_post_img_mask = A.Compose([
            A.Resize(self.image_size, self.image_size)
        ])

        self.transform_post_edge = A.Compose([
            A.Resize(self.image_size // 4, self.image_size // 4), # specially for edge mask, as the paper uses H/4 and W/4
        ])

        self.transform_train = A.ReplayCompose([
            A.HorizontalFlip(),
            A.VerticalFlip(),
            ToTensorV2()
        ])

        self.transform_val = A.Compose([
            ToTensorV2()
        ])

    def __getitem__(self, item):
        # ----------
        # Read input image
        # ----------
        input_file_name = self.input_image_paths[item]
        try:
            input = cv2.cvtColor(cv2.imread(input_file_name), cv2.COLOR_BGR2RGB)
        except:
            print('Failed to load image {}'.format(input_file_name))
            return None
        
        height, width, _ = input.shape

        # ----------
        # Read mask
        # ----------
        mask_file_name = self.mask_image_paths[item]
        if (mask_file_name == "None"):
            mask = np.zeros((height, width), np.uint8) # a totally black mask for real image
        else:
            mask = cv2.imread(mask_file_name, cv2.IMREAD_GRAYSCALE)

        # ----------
        # Read edge
        # ----------
        edge_file_name = self.edge_image_paths[item]
        if (edge_file_name == "None"):
            edge = np.zeros((height, width), np.uint8) # a totally black edge mask for real image
        else:
            edge = cv2.imread(edge_file_name, cv2.IMREAD_GRAYSCALE)

        # ----------
        # Apply transform (the same for both image and mask)
        # ----------
        post_transformed_img = self.transform_post_img_mask(image=input)['image']
        post_transformed_mask = self.transform_post_img_mask(image=mask)['image']
        post_transformed_edge = self.transform_post_edge(image=edge)['image']

        if (not self.val):
            input_data = self.transform_train(image=post_transformed_img)
            mask = A.ReplayCompose.replay(input_data['replay'], image=post_transformed_mask)['image']
            edge = A.ReplayCompose.replay(input_data['replay'], image=post_transformed_edge)['image']

            input = input_data['image']
        else:
            input = self.transform_val(image=post_transformed_img)['image']
            mask = self.transform_val(image=post_transformed_mask)['image']
            edge = self.transform_val(image=post_transformed_edge)['image']

        input = input / 255.0
        mask = mask / 255.0
        edge = edge / 255.0

        return input, mask, edge, self.labels[item]

    def __len__(self):
        return len(self.input_image_paths)
