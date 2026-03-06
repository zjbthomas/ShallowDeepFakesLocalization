import cv2
import numpy as np
import os

import torch
import torchvision.transforms as transforms

import onnxruntime

import albumentations as A
from albumentations.pytorch import ToTensorV2

onnx_file_name = "ours.onnx"

ort_session = onnxruntime.InferenceSession(onnx_file_name)  

# transforms
transform = A.Compose([
    A.Resize(512, 512),
    ToTensorV2()
])

transform_pil = transforms.Compose([transforms.ToPILImage()])

# load image
img = cv2.cvtColor(cv2.imread('./6.png'), cv2.COLOR_BGR2RGB)
ori_size = img.shape

# resize to fit model
img = transform(image = img)['image'].unsqueeze(0)
img = img / 255.0

img = img.numpy()

ort_inputs = {ort_session.get_inputs()[0].name: img} 

ort_output = ort_session.run(['output_seg'], ort_inputs)[0]

seg = torch.from_numpy(ort_output)

seg = torch.sigmoid(seg).detach().cpu()
seg = [np.array(transform_pil(seg[i])) for i in range(len(seg))]

if len(seg) != 1:
    print("%s seg size not 1")
    exit()
else:
    seg = seg[0].astype(np.uint8)
seg = cv2.resize(seg, (ori_size[1], ori_size[0])) # the order of size here is important

save_seg = seg / 255.0
save_seg = (save_seg > 0.5).astype(np.float64)
save_seg = (save_seg * 255).astype(np.uint8)

# save prediction
cv2.imwrite('6_out.png', save_seg.astype(np.uint8))
