import detectormodel
import torch
import cv2
import visualizer

device = torch.device('cuda')

model=detectormodel.load_model(6,'weights/model75.pth')
model.to(device)
image = cv2.imread('data/images/image_00131.jpeg')
boxes,labels=detectormodel.eval_model(device,model,image,0.7)
visualizer.draw_detected(image,boxes,labels)
