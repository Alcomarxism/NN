import torchvision
import tqdm
import torchmetrics
import torch
import cv2
from collections import OrderedDict

class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 64, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),

            torch.nn.Conv2d(64, 128, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),

            torch.nn.Conv2d(128, 256, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),

        )
        self.out_channels = 256

    def forward(self, x):
        x = self.features(x)
        return OrderedDict([('0', x)])


def build_model(num_classes):
    backbone=Backbone()
    anchor_generator = torchvision.models.detection.rpn.AnchorGenerator(
        sizes=((32, 64, 128, 256, 512),),
        aspect_ratios=((0.5, 1.0, 2.0),)
    )

    roi_pooler = torchvision.ops.MultiScaleRoIAlign(
        featmap_names=['0'],
        output_size=7,
        sampling_ratio=2
    )

    model = torchvision.models.detection.FasterRCNN(
        backbone,
        num_classes=num_classes + 1,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler
    )
    
    return model

def load_model(num_classes,weights_file):
    model= build_model(num_classes)
    state_dict = torch.load(weights_file)
    model.load_state_dict(state_dict)
    return model

def fit_model(device,model,epochs,train_loader,val_loader):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    metric = torchmetrics.detection.mean_ap.MeanAveragePrecision(iou_type="bbox")
    metric.to(device)
    for epoch in range(epochs):       
        loss_sum = 0.0
        progress_bar = tqdm.tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", unit="batch")
        model.train()
        for i, (images, targets) in enumerate(progress_bar):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            optimizer.zero_grad()    
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            losses.backward()
            optimizer.step()
            loss_sum += losses.item()
            progress_bar.set_postfix(loss=f"{loss_sum / (i + 1):.4f}")
        calculate_metric(device,model,metric,val_loader)
        torch.save(model.state_dict(), 'weights/model'+str(epoch)+'.pth')   
        
def calculate_metric(device,model,metric,loader):
    model.eval()
    metric.reset()
    with torch.no_grad():
        for images, targets in loader:
            images = [img.to(device) for img in images]
            preds = model(images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            metric.update(preds, targets)
    results = metric.compute()
    print(f"mAP: {results['map']:.4f}")

def eval_model(device,model,image,conf_level):
    model.eval()
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_tensor = torch.tensor(image, dtype=torch.float32).permute(2,0,1) / 255.0 
    model.eval()
    with torch.no_grad():
        prediction = model([image_tensor.to(device)])[0]
    boxes = prediction['boxes'].cpu().numpy()
    labels = prediction['labels'].cpu().numpy()
    scores = prediction['scores'].cpu().numpy()
    mask = scores > conf_level
    return boxes[mask],labels[mask]
