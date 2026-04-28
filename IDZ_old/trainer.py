import torch
import matplotlib.pyplot as plt
import cv2
import albumentations as A
import numpy as np
import detectormodel
import milairdataset

img_dir='data/images'
ann_dir='data/annotations'
img_size=(256,256)
batch_size=2
val_size=0.2
epochs=100

train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.2, rotate_limit=15, p=0.5),
    A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15, p=0.3),
], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels']))


def collate_fn(batch):
    return tuple(zip(*batch))

dataset=milairdataset.MilairDataset(img_dir,ann_dir,img_size,train_transform)
train_ds, val_ds = torch.utils.data.random_split(dataset, [len(dataset)-int(val_size*len(dataset)), int(val_size*len(dataset))])

train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

model=detectormodel.build_model(dataset.getNumClasses())

device = torch.device('cuda')
model.to(device)

detectormodel.fit_model(device,model,epochs,train_loader,val_loader)

