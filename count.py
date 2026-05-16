from ultralytics import YOLO
import os
import random
import cv2
from PIL import Image

def random_image_picker(folder_path: str) -> str:
    all_items = os.listdir(folder_path)
    image_files = [item for item in all_items if item.lower().endswith(('.jpg'))]

    if image_files:
        random_image = random.choice(image_files)
        return os.path.join(folder_path, random_image)

def count_object(result) -> dict:
    class_names = result.names

    counts = {
        "car": 0,
        "people": 0
    }

    for box in result.boxes:
        class_id = int(box.cls[0])
        detected_name = class_names[class_id].lower()
        
        if detected_name in counts:
            counts[detected_name] += 1
        
        elif "person" in detected_name or "pedestrian" in detected_name:
            counts["people"] += 1

    return counts

def draw_boxes(result):
    image_with_boxes = result.plot()
    image_with_boxes = cv2.cvtColor(image_with_boxes, cv2.COLOR_BGR2RGB)
    image_with_boxes = Image.fromarray(image_with_boxes)

    image_with_boxes.show() 

model = YOLO("runs/detect/train-8/weights/best.pt")


def main():
    image_path = random_image_picker("visdrone-dataset/VisDrone_Dataset/VisDrone2019-DET-test-dev/images")
    result = model(image_path)
    print(count_object(result[0]))
    draw_boxes(result[0])


if __name__ == "__main__":
    main()

