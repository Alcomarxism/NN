import detector
import torch
import torchmetrics
import supervision as sv
from torch.utils.tensorboard import SummaryWriter
import shutil
import os
import numpy as np
import cv2

img_dir='data/images'
ann_dir='data/annotations'
img_size=(512,512)
batch_size=32
num_epochs = 200
val_size=0.2
grid_size=(16,16)
conf_level=0.5
IoU_treshhold = 0.0

device = torch.device('cuda')

if os.path.exists('logs'):
    shutil.rmtree('logs')
train_writer = SummaryWriter('logs/train')
val_writer = SummaryWriter('logs/validate')

svdataset = sv.DetectionDataset.from_pascal_voc(images_directory_path=img_dir, annotations_directory_path=ann_dir)
class_names = svdataset.classes

class_count = [0 for _ in range(len(class_names))]
for p in svdataset.image_paths:
    for cls in svdataset.annotations[p].class_id:
        class_count[cls] += 1
for id in range(len(class_names)):
    print(f'{class_names[id]}: {class_count[id]}')

for i,p in enumerate(svdataset.image_paths):
    image = cv2.imread(p)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    boxes = svdataset.annotations[p].xyxy
    classes = svdataset.annotations[p].class_id
    detections = sv.Detections(xyxy = boxes, class_id = classes)
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    labels=[class_names[cls] for cls in classes]
    annotated_img = box_annotator.annotate(scene = image.copy(), detections = detections)
    annotated_img = label_annotator.annotate(scene = annotated_img, detections = detections, labels = labels)
    val_writer.add_image(f'Dataset/{i}', annotated_img, dataformats='HWC')
        
    
sv_train, sv_val = svdataset.split(split_ratio = 1-val_size,shuffle=True)

train_ds=detector.MilairDataset(device,sv_train,img_size,grid_size,True)
val_ds=detector.MilairDataset(device,sv_val,img_size,grid_size,False)

train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size)
val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size)

box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()
for  batch_id, (images, targets) in enumerate(train_loader):
    targets = detector.nms_filter(targets,conf_level,IoU_treshhold)
    for i,target in enumerate(targets):
        boxes = target['boxes'].cpu().numpy()
        classes = target['labels'].cpu().numpy()
        boxes = np.array([detector.box_denormalize(box,img_size) for box in boxes])
        image=detector.tensor_to_img(images[i])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detections = sv.Detections(xyxy=boxes, class_id=classes)
        labels=[class_names[cls] for cls in classes]
        annotated_img = box_annotator.annotate(scene=image.copy(), detections=detections)
        annotated_img = label_annotator.annotate(scene=annotated_img,detections=detections,labels=labels)
        train_writer.add_image('Train/'+str(i+batch_size*batch_id), annotated_img, dataformats='HWC') 

model=detector.DetectorModel(len(svdataset.classes),grid_size)
model.to(device)

criterion=detector.Loss()
criterion.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4,weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=20, min_lr=1e-6)

iou_metric = torchmetrics.detection.IntersectionOverUnion(box_format='xyxy')
iou_metric.to(device)
map_metric = torchmetrics.detection.MeanAveragePrecision(box_format='xyxy',iou_thresholds=[0.1], class_metrics=True)
map_metric.to(device)

for epoch in range(num_epochs):
    print('Epoch', epoch)
    model.train()
    for images, targets in train_loader:
        optimizer.zero_grad()
        predicts = model(images)
        total_loss = criterion(predicts,targets)
        total_loss.backward()
        optimizer.step()
        predicts['labels'] = predicts['labels'].argmax(-1)
        predicts = detector.nms_filter(predicts,conf_level,IoU_treshhold)
        targets = detector.nms_filter(targets,conf_level,IoU_treshhold)
        iou_metric.update(predicts, targets)
        map_metric.update(predicts,targets)

    train_iou_result = iou_metric.compute()
    iou_metric.reset()
    train_map_results = map_metric.compute()
    map_metric.reset()
    train_loss = criterion.get_loss_sum()
    criterion.clear_loss_sum()

    model.eval()
    with torch.no_grad():
        for  batch_id, (images, targets) in enumerate(val_loader):
            predicts = model(images)
            criterion(predicts,targets)
            predicts['labels'] = predicts['labels'].argmax(-1)
            predicts = detector.nms_filter(predicts,conf_level,IoU_treshhold)
            targets = detector.nms_filter(targets,conf_level,IoU_treshhold)
            iou_metric.update(predicts, targets)
            map_metric.update(predicts,targets)
            if epoch%10 == 0:
                box_annotator = sv.BoxAnnotator()
                label_annotator = sv.LabelAnnotator()
                for i,predict in enumerate(predicts):
                    boxes = predict['boxes'].cpu().numpy()
                    classes = predict['labels'].cpu().numpy()
                    boxes = np.array([detector.box_denormalize(box,img_size) for box in boxes])
                    image=detector.tensor_to_img(images[i])
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    if boxes.size>0:
                        detections = sv.Detections(xyxy=boxes, class_id=classes)
                        labels=[class_names[cls] for cls in classes]
                        annotated_img = box_annotator.annotate(scene=image.copy(), detections=detections)
                        annotated_img = label_annotator.annotate(scene=annotated_img,detections=detections,labels=labels)
                        val_writer.add_image('Validate/'+str(i+batch_size*batch_id), annotated_img,global_step=epoch, dataformats='HWC') 
                    else:
                        val_writer.add_image('Validate/'+str(i+batch_size*batch_id), image,global_step=epoch, dataformats='HWC') 

    val_iou_result = iou_metric.compute()
    iou_metric.reset()
    val_map_results = map_metric.compute()
    map_metric.reset()
    val_loss = criterion.get_loss_sum()
    scheduler.step(val_loss['loss_sum'])
    criterion.clear_loss_sum()

    train_writer.add_scalar('Metrics/IoU', train_iou_result['iou'], epoch)
    val_writer.add_scalar('Metrics/IoU', val_iou_result['iou'], epoch)
    train_writer.add_scalar('Metrics/mAP', train_map_results['map'], epoch)
    val_writer.add_scalar('Metrics/mAP', val_map_results['map'], epoch)
    train_writer.add_scalar('Metrics/mAR', train_map_results['mar_100'], epoch)
    val_writer.add_scalar('Metrics/mAR', val_map_results['mar_100'], epoch)
    for i, ap in enumerate(train_map_results['map_per_class']):
        train_writer.add_scalar('AP_per_classes/'+class_names[i], ap.item(), epoch)
    for i, ap in enumerate(val_map_results['map_per_class']):
        val_writer.add_scalar('AP_per_classes/'+class_names[i], ap.item(), epoch)
    for i, ap in enumerate(train_map_results['mar_100_per_class']):
        train_writer.add_scalar('AR_per_classes/'+class_names[i], ap.item(), epoch)
    for i, ap in enumerate(val_map_results['mar_100_per_class']):
        val_writer.add_scalar('AR_per_classes/'+class_names[i], ap.item(), epoch)
    for comp in train_loss:
        train_writer.add_scalar('Loss/'+comp, train_loss[comp], epoch)
    for comp in val_loss:
        val_writer.add_scalar('Loss/'+comp, val_loss[comp], epoch)
