import cv2
import os
from PIL import Image
from ultralytics import YOLO
import random
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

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


def random_image_picker(folder_path: str) -> str:
    all_items = os.listdir(folder_path)
    image_files = [item for item in all_items if item.lower().endswith(('.jpg'))]

    if image_files:
        random_image = random.choice(image_files)
        return os.path.join(folder_path, random_image)


def generate_task5_visualizations(result_obj, image_path: str):
    annotated_frame = result_obj.plot()
    
    counts = count_object(result_obj)
    
    display_text = f"Total Humans: {counts['people']} | Total Cars: {counts['car']}"
    
    position = (20, 45)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.2
    thickness = 3
    
    cv2.putText(annotated_frame, display_text, position, font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(annotated_frame, display_text, position, font, scale, (0, 255, 0), thickness, cv2.LINE_AA)
    
    rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    processed_result = Image.fromarray(rgb_frame)
    
    processed_result.show()
    
    output_dir = "evaluation_results"
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"evaluated_{os.path.basename(image_path)}")
    processed_result.save(save_path)
    print(f" Processed output successfully saved to: {save_path}")




def plot_yolo_evaluation_metrics(csv_path: str):
    if not os.path.exists(csv_path):
        print(f" Error: Could not find results.csv at {csv_path}")
        return

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()  # Strip any accidental hidden spaces in headers
    
    epoch_col = 'epoch' if 'epoch' in df.columns else df.columns[0]

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Task-05: Model Training Convergence & Performance Metrics", fontsize=16, fontweight='bold', y=0.96)


    train_box = 'train/box_loss' if 'train/box_loss' in df.columns else 'train/box_om'
    val_box = 'val/box_loss' if 'val/box_loss' in df.columns else 'val/box_om'
    
    if train_box in df.columns:
        sns.lineplot(data=df, x=epoch_col, y=train_box, ax=axes[0, 0], label='Train Box Loss', color='#2ecc71', linewidth=2)
    if val_box in df.columns:
        sns.lineplot(data=df, x=epoch_col, y=val_box, ax=axes[0, 0], label='Val Box Loss', color='#e74c3c', linewidth=2, linestyle='--')
    axes[0, 0].set_title("Bounding Box Regression Loss", fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel("Epochs")
    axes[0, 0].set_ylabel("Loss Value")


    train_cls = 'train/cls_loss' if 'train/cls_loss' in df.columns else 'train/cls_om'
    val_cls = 'val/cls_loss' if 'val/cls_loss' in df.columns else 'val/cls_om'
    
    if train_cls in df.columns:
        sns.lineplot(data=df, x=epoch_col, y=train_cls, ax=axes[0, 1], label='Train Cls Loss', color='#3498db', linewidth=2)
    if val_cls in df.columns:
        sns.lineplot(data=df, x=epoch_col, y=val_cls, ax=axes[0, 1], label='Val Cls Loss', color='#9b59b6', linewidth=2, linestyle='--')
    axes[0, 1].set_title("Classification Loss", fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel("Epochs")
    axes[0, 1].set_ylabel("Loss Value")


    precision_col = 'metrics/precision(B)' if 'metrics/precision(B)' in df.columns else None
    recall_col = 'metrics/recall(B)' if 'metrics/recall(B)' in df.columns else None
    
    if not precision_col:
        precision_col = [c for c in df.columns if 'precision' in c.lower()][0]
    if not recall_col:
        recall_col = [c for c in df.columns if 'recall' in c.lower()][0]

    sns.lineplot(data=df, x=epoch_col, y=precision_col, ax=axes[1, 0], label='Precision', color='#1abc9c', linewidth=2)
    sns.lineplot(data=df, x=epoch_col, y=recall_col, ax=axes[1, 0], label='Recall', color='#f1c40f', linewidth=2)
    axes[1, 0].set_title("Precision & Recall Trends", fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel("Epochs")
    axes[1, 0].set_ylabel("Score (0 - 1)")
    axes[1, 0].set_ylim(0, 1.05)

    map50_col = 'metrics/mAP50(B)' if 'metrics/mAP50(B)' in df.columns else [c for c in df.columns if 'map50' in c.lower() and '95' not in c.lower()][0]
    map95_col = 'metrics/mAP50-95(B)' if 'metrics/mAP50-95(B)' in df.columns else [c for c in df.columns if 'map50-95' in c.lower() or 'map50_95' in c.lower()][0]

    sns.lineplot(data=df, x=epoch_col, y=map50_col, ax=axes[1, 1], label='mAP @ 0.50', color='#e67e22', linewidth=2)
    sns.lineplot(data=df, x=epoch_col, y=map95_col, ax=axes[1, 1], label='mAP @ 0.50:0.95', color='#34495e', linewidth=2)
    axes[1, 1].set_title("Mean Average Precision (mAP)", fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel("Epochs")
    axes[1, 1].set_ylabel("Score (0 - 1)")
    axes[1, 1].set_ylim(0, 1.05)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    output_img_path = os.path.join(os.path.dirname(csv_path), "evaluation_metrics_dashboard.png")
    plt.savefig(output_img_path, dpi=300)
    print(f"Dashboard successfully saved to disk as: {output_img_path}")
    
    plt.show()




if __name__ == '__main__':
    model = YOLO("runs/detect/train-8/weights/best.pt")
    csv_file_location = "runs/detect/train-8/results.csv"
    
    test_image_path = random_image_picker("visdrone-dataset/VisDrone_Dataset/VisDrone2019-DET-test-dev/images")
    
    if test_image_path:
        results = model(test_image_path)
        generate_task5_visualizations(results[0], test_image_path)
    

    plot_yolo_evaluation_metrics(csv_file_location)
    
