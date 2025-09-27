import torch
import torch.nn.functional as F
import sys
import torch.nn as nn
import numpy as np
import os, argparse
import cv2
from Code.lib.model_RFNet import RFNet
from Code.utils.data import test_dataset
from Code.utils.options import opt
from PIL import Image

# Determine device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

#set device for test
if torch.cuda.is_available():
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id
    print('USE GPU {}'.format(opt.gpu_id))


#load the model
model = RFNet(32,50)
model.load_state_dict(torch.load('/hy-tmp/output/checkpoint.pth', map_location=device))
model.to(device)
model.eval()

#test
save_path = '/hy-tmp/output/predictions/'
if not os.path.exists(save_path):
    os.makedirs(save_path)

image_root = opt.val_rgb_root
gt_root = opt.val_gt_root # Not used in prediction, but required by loader
depth_root = opt.val_depth_root

test_loader = test_dataset(image_root, gt_root, depth_root, opt.trainsize)

for i in range(test_loader.size):
    image, gt, depth, name, image_for_post = test_loader.load_data()

    image = image.to(device)
    depth = depth.to(device)

    with torch.no_grad():
        pre_res = model(image,depth)
        
    res = pre_res
    # Resize prediction to original image size
    original_size = image_for_post.size
    res = F.upsample(res, size=original_size[::-1], mode='bilinear', align_corners=False)
    res = res.sigmoid().data.cpu().numpy().squeeze()
    res = (res - res.min()) / (res.max() - res.min() + 1e-8)

    print('save img to: ', os.path.join(save_path, name))
    cv2.imwrite(os.path.join(save_path, name), res * 255)

print('Test Done!')