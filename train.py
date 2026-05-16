from ultralytics import YOLO

def train_model():
    model = YOLO("yolo26s.pt")

    results = model.train(
        data = "./visdrone-dataset/VisDrone_Dataset/visdrone.yaml",
        epochs = 5,
        imgsz = 640,
        batch = 16,
        device = "0"
    )

    return results


if __name__ == "__main__":
    train_model()
