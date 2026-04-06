from ultralytics import YOLO
import cv2
import os

model = YOLO("yolov8n.pt")

input_folder = "../data/input_images"
output_folder = "../data/detections"

os.makedirs(output_folder, exist_ok=True)

for img in os.listdir(input_folder):

    path = os.path.join(input_folder, img)

    results = model(path)

    annotated = results[0].plot()

    save_path = os.path.join(output_folder, img)

    cv2.imwrite(save_path, annotated)

print("Detection completed")