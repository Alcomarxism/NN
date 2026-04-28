import torch
import cv2
import torch
import numpy as np
import albumentations as A

def box_normalize(box,img_size):
    return np.array([box[0]/img_size[0],box[1]/img_size[1],box[2]/img_size[0],box[3]/img_size[1]])

def box_denormalize(box,img_size):
    return np.array([box[0]*img_size[0],box[1]*img_size[1],box[2]*img_size[0],box[3]*img_size[1]])

def img_to_tensor(device,image):
    tensor = torch.tensor(image, dtype=torch.float32).permute(2,0,1)/255.0
    return tensor.to(device)

def tensor_to_img(tensor):
    image = tensor.permute(1, 2, 0).cpu().numpy() * 255.0
    return image.astype('uint8')

def annotations_to_tensor(device,boxes,classes,orig_img_size,grid_size):
    confs_tensor=torch.zeros((grid_size[1], grid_size[0]),dtype=torch.float32)
    boxes_tensor=torch.zeros((4, grid_size[1], grid_size[0]),dtype=torch.float32)
    classes_tensor=torch.zeros((grid_size[1], grid_size[0]),dtype=torch.long)
    for box, cls in zip(boxes,classes):
        box=box_normalize(box,orig_img_size)
        box_center=((box[2]+box[0])/2,(box[3]+box[1])/2)
        ceil=(int(box_center[0]*grid_size[0]),int(box_center[1]*grid_size[1]))
        boxes_tensor[0,ceil[1],ceil[0]]=box[0]
        boxes_tensor[1,ceil[1],ceil[0]]=box[1]
        boxes_tensor[2,ceil[1],ceil[0]]=box[2]
        boxes_tensor[3,ceil[1],ceil[0]]=box[3]
        classes_tensor[ceil[1],ceil[0]]=cls
        confs_tensor[ceil[1],ceil[0]]=1.0
    confs_tensor = confs_tensor.flatten()
    boxes_tensor = boxes_tensor.flatten(1).permute(1, 0)
    classes_tensor = classes_tensor.flatten()
    return {'scores': confs_tensor.to(device), 'boxes': boxes_tensor.to(device),  'labels': classes_tensor.to(device)  }


def nms_filter(outputs, conf_level, iou_threshold):
    device = outputs['scores'].device
    batch_size, batch_length = outputs['scores'].shape
    mask = outputs['scores'] > conf_level
    confs = outputs['scores'][mask]
    boxes = outputs['boxes'][mask]
    classes = outputs['labels'][mask]
    batch_indices = torch.arange(batch_size, device=device).view(-1, 1).expand(batch_size,batch_length)
    batch_indices = batch_indices[mask]
    boxes_for_nms = boxes + (batch_indices * 2.0)[:, None]
    x1, y1, x2, y2 = boxes_for_nms[:, 0], boxes_for_nms[:, 1], boxes_for_nms[:, 2], boxes_for_nms[:, 3]
    areas = (x2-x1)*(y2-y1)
    _, order = confs.sort(0, descending=True)
    is_keep = torch.ones_like(confs, dtype=torch.bool)
    for i in range(len(order)):
        idx = order[i]
        if not is_keep[idx]:
            continue
        remaining_indices = order[i + 1:]
        if remaining_indices.numel() == 0:
            break
        active_mask = is_keep[remaining_indices]
        current_indices = remaining_indices[active_mask]
        if current_indices.numel() == 0:
            break
        xx1 = torch.max(x1[current_indices], x1[idx])
        yy1 = torch.max(y1[current_indices], y1[idx])
        xx2 = torch.min(x2[current_indices], x2[idx])
        yy2 = torch.min(y2[current_indices], y2[idx])
        inter = torch.clamp(xx2 - xx1, min=0.0) * torch.clamp(yy2 - yy1, min=0.0)
        iou = inter / (areas[idx] + areas[current_indices] - inter)
        invalid_mask = iou > iou_threshold
        is_keep[current_indices[invalid_mask]] = False
    confs, boxes, classes, batch_indices = confs[is_keep],boxes[is_keep],classes[is_keep],batch_indices[is_keep]
    results = []
    for i in range(batch_size):
        img_mask = (batch_indices == i)
        results.append({
            'scores': confs[img_mask],
            'boxes': boxes[img_mask],
            'labels': classes[img_mask]
        })
    return results

class MilairDataset(torch.utils.data.Dataset):
    def __init__(self,device, dataset,img_size,grid_size,is_train):
        self.dataset=dataset
        self.img_size=img_size
        self.grid_size=grid_size
        self.device=device
        self.is_train=is_train
        self.train_transforms=A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Perspective(scale=(0.02, 0.05), p=0.5),
            A.ShiftScaleRotate(shift_limit=0.25, scale_limit=0.25, rotate_limit=45, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=20, val_shift_limit=15, p=0.5),
            A.CLAHE(clip_limit=4.0, p=0.5),
            A.GaussNoise(p=0.5),
            A.RandomSizedBBoxSafeCrop(width=512, height=512, p=0.5),
            A.Resize(512, 512, p=1.0)
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels']))
        self.val_transforms=A.Compose([
            A.Resize(512, 512, p=1.0)
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels']))
    def __len__(self):
        return len(self.dataset.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.dataset.image_paths[idx]
        image = cv2.imread(image_path)
        boxes = self.dataset.annotations[image_path].xyxy
        classes = self.dataset.annotations[image_path].class_id
        if self.is_train:
            transformed = self.train_transforms(image=image, bboxes=boxes, class_labels=classes)
        else:
            transformed = self.val_transforms(image=image, bboxes=boxes, class_labels=classes)
        image = transformed['image']
        boxes = transformed['bboxes']
        classes = transformed['class_labels']
        orig_size = (image.shape[1],image.shape[0])
        image_tensor = img_to_tensor(self.device,image)
        return image_tensor,annotations_to_tensor(self.device,boxes,classes,orig_size,self.grid_size)

class ResBlock(torch.nn.Module):
    def __init__(self, in_channels,out_channels):
        super().__init__()
        self.stride = out_channels // in_channels
        self.block = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, out_channels, kernel_size=3,stride=self.stride, padding=1, bias=False),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.LeakyReLU(0.01),
            torch.nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            torch.nn.BatchNorm2d(out_channels)
        )
        if self.stride==1:
            self.shortcut = torch.nn.Identity()
        else:
            self.shortcut = torch.nn.Sequential(
                torch.nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=self.stride, bias=False),
                torch.nn.BatchNorm2d(out_channels)
            )
        self.activ = torch.nn.LeakyReLU(0.01)

    def forward(self, x):
        return self.activ(self.block(x)+self.shortcut(x))

class SPP(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.m1 = torch.nn.MaxPool2d(5, stride=1,padding=2)
        self.m2 = torch.nn.MaxPool2d(9, stride=1, padding=4)
        self.m3 = torch.nn.MaxPool2d(13, stride=1, padding=6)

        self.conv_final = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels * 4, out_channels, kernel_size=1, bias=False),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.LeakyReLU(0.01)
        )

    def forward(self, x):
        x = torch.cat([x, self.m1(x), self.m2(x), self.m3(x)], dim=1)
        return self.conv_final(x)

class DetectorModel(torch.nn.Module):
    def __init__(self,num_classes,grid_size):
        super().__init__()

        self.grid_size=grid_size

        self.backbone = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, kernel_size=3, stride=2, bias=False),
            torch.nn.BatchNorm2d(32),
            torch.nn.LeakyReLU(0.01),
            ResBlock(32, 64),
            ResBlock(64, 128),  
            ResBlock(128, 256),
            ResBlock(256, 512), 
            SPP(512,512)
        )

        self.conf_detector = torch.nn.Sequential(
            torch.nn.Conv2d(512, 1, kernel_size=1),
            torch.nn.Sigmoid()
        )
        self.xy_detector = torch.nn.Sequential( 
            torch.nn.Conv2d(512, 2, kernel_size=1),
            torch.nn.Sigmoid()
        )
        self.wh_detector = torch.nn.Sequential(
            torch.nn.Conv2d(512, 2, kernel_size=1),
            torch.nn.Softplus()
        )
        self.class_detector =torch.nn.Sequential(
            torch.nn.Conv2d(512, num_classes, kernel_size=1),
            torch.nn.LogSoftmax(dim=1)
        ) 

    def ceil_xywh_to_absolute_xyxy(self,xys,whs):
        device = xys.device
        grid_y, grid_x = torch.meshgrid(torch.arange(self.grid_size[1], device=device), torch.arange(self.grid_size[0], device=device), indexing='ij')
        grid_x = grid_x.view(1, 1, self.grid_size[1], self.grid_size[0]).float()
        grid_y = grid_y.view(1, 1, self.grid_size[1], self.grid_size[0]).float()
        abs_x = (xys[:, 0:1] + grid_x) / self.grid_size[0]
        abs_y = (xys[:, 1:2] + grid_y) / self.grid_size[1]
        abs_w = whs[:, 0:1] / self.grid_size[0]
        abs_h = whs[:, 1:2] / self.grid_size[1]
        x1 = abs_x - abs_w / 2 
        y1 = abs_y - abs_h / 2 
        x2 = abs_x + abs_w / 2 
        y2 = abs_y + abs_h / 2 
        return torch.cat([x1, y1, x2, y2], dim=1)

    def forward(self, x):
        features = self.backbone(x)
        confs = self.conf_detector(features)
        xys = self.xy_detector(features)
        whs = self.wh_detector(features)
        classes=self.class_detector(features)
        boxes = self.ceil_xywh_to_absolute_xyxy(xys,whs)
        boxes = boxes.flatten(2).permute(0, 2, 1)
        confs = confs.flatten(1)
        classes = classes.flatten(2).permute(0, 2, 1)
        return {'scores': confs, 'boxes': boxes,  'labels': classes  }

class Loss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.confs_loss = torch.nn.BCELoss(reduction='mean')
        self.class_loss = torch.nn.NLLLoss(reduction='mean')
        self.clear_loss_sum()

    def IoU_Loss(self,output_boxes,target_boxes):
        x1_o, y1_o, x2_o, y2_o = output_boxes[:, 0], output_boxes[:, 1], output_boxes[:, 2], output_boxes[:, 3]
        x1_t, y1_t, x2_t, y2_t = target_boxes[:, 0], target_boxes[:, 1], target_boxes[:, 2], target_boxes[:, 3]
        x1_i, y1_i, x2_i, y2_i = torch.max(x1_o, x1_t), torch.max(y1_o, y1_t), torch.min(x2_o, x2_t), torch.min(y2_o, y2_t)
        inter_area = torch.clamp(x2_i-x1_i,min=0)*torch.clamp(y2_i-y1_i,min=0)
        output_area = torch.clamp(x2_o-x1_o,min=0)*torch.clamp(y2_o-y1_o,min=0)
        target_area = torch.clamp(x2_t-x1_t,min=0)*torch.clamp(y2_t-y1_t,min=0)
        union_area = output_area + target_area - inter_area
        iou = inter_area / union_area
        loss = (1.0 - iou).mean()
        return loss
    
    def forward(self, predicts, targets):
        obj_mask = targets['scores'] > 0.9 
        noobj_mask = targets['scores'] < 0.1
        loss_obj = self.confs_loss(predicts['scores'][obj_mask], targets['scores'][obj_mask])
        loss_noobj = self.confs_loss(predicts['scores'][noobj_mask], targets['scores'][noobj_mask])
        loss_IoU = self.IoU_Loss(predicts['boxes'][obj_mask], targets['boxes'][obj_mask])
        loss_classes = self.class_loss(predicts['labels'][obj_mask], targets['labels'][obj_mask])
        total_loss = loss_IoU+loss_classes+loss_obj+loss_noobj
        self.loss_sum['loss_sum'] += total_loss.item()
        self.loss_sum['loss_obj_sum'] += loss_obj.item()
        self.loss_sum['loss_noobj_sum'] += loss_noobj.item()
        self.loss_sum['loss_IoU_sum'] += loss_IoU.item()    
        self.loss_sum['loss_classes_sum'] += loss_classes.item()
        self.idx += 1
        return total_loss
    
    def clear_loss_sum(self):
        self.loss_sum = {
            'loss_sum': 0.0,
            'loss_obj_sum': 0.0,
            'loss_noobj_sum': 0.0,
            'loss_IoU_sum': 0.0,
            'loss_classes_sum': 0.0,
        }
        self.idx = 0

    def get_loss_sum(self):
        return {comp: self.loss_sum[comp]/self.idx for comp in self.loss_sum}

