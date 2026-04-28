import cv2
import supervision as sv
import matplotlib.pyplot as plt

CLASSES = ['none','f16', 'f15', 'seahawk', 'ah64', 'cougar', 'chinook']

def draw_detected(image,boxes,labels):
    detections = sv.Detections(xyxy=boxes, class_id=labels)
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    labels = [f"{CLASSES[class_id]}" for class_id in detections.class_id]
    annotated_frame = box_annotator.annotate(scene=image.copy(), detections=detections)
    annotated_frame = label_annotator.annotate(scene=annotated_frame,detections=detections,labels=labels)
    plt.imshow(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()