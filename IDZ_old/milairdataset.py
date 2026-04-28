import cv2
import torch
import supervision as sv
import numpy as np

class MilairDataset(torch.utils.data.Dataset):
    def __init__(self, img_dir,ann_dir,img_size,augmentator):
        self.dataset = sv.DetectionDataset.from_pascal_voc(images_directory_path=img_dir, annotations_directory_path=ann_dir)
        self.img_size=img_size
        self.augmentator=augmentator
        
    def __len__(self):
        return len(self.dataset.image_paths)
    
    def getNumClasses(self):
        return len(self.dataset.classes)
    
    def __getitem__(self, idx):
        image_path = self.dataset.image_paths[idx]
        image = cv2.imread(image_path)
        original_h, original_w = image.shape[:2]
        scale_x = self.img_size[0] / original_w
        scale_y = self.img_size[1] / original_h
        image = cv2.resize(image, self.img_size)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) 
        boxes = self.dataset.annotations[image_path].xyxy.copy()
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y
        labels = self.dataset.annotations[image_path].class_id
        augmented = self.augmentator(image=image, bboxes=boxes, class_labels=labels)
        image = augmented['image']
        boxes = np.array(augmented['bboxes'])
        labels = np.array(augmented['class_labels'])
        image_tensor = torch.tensor(image, dtype=torch.float32).permute(2,0,1)/255.0
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.int64) + 1
        return image_tensor, {"boxes": boxes_tensor, "labels": labels_tensor}