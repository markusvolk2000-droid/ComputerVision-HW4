from ultralytics import YOLO
from pathlib import Path

def train_model(dataset_yaml: str = "airplane_dataset/dataset.yaml",
                epochs: int = 50, batch: int = 16, imgsz: int = 640, device: str = "0"):
    if not Path(dataset_yaml).exists():
        raise FileNotFoundError(f"Файл {dataset_yaml} не найден. Запустите сначала 1_prepare_dataset.py")
        
    model = YOLO("yolov8n.pt")  # предобученная на COCO (самолёты уже частично известны)
    
    print("🚀 Запуск обучения...")
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,  # "cpu" если нет GPU
        patience=10,
        augment=True,
        save=True,
        project="runs/detect",
        name="airplane_exp",
        verbose=True
    )
    print(f"✅ Обучение завершено. Лучшая модель: runs/detect/airplane_exp/weights/best.pt")
    return results

if __name__ == "__main__":
    # device="cpu" для процессора, "0" для первой GPU
    train_model(device="cpu")