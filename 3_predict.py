from ultralytics import YOLO
from pathlib import Path

def predict(source: str = "test_plane.jpg", 
            model_path: str = "runs/detect/runs/detect/airplane_exp/weights/best.pt",
            conf: float = 0.4, save: bool = True):
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Модель {model_path} не найдена. Сначала обучите модель.")
        
    model = YOLO(model_path)
    results = model.predict(source=source, conf=conf, save=save, verbose=True)
    
    for r in results:
        out_name = f"pred_{Path(source).stem}.jpg"
        r.save(filename=out_name)
        print(f"Результат сохранён в {out_name}")
        # Вывод найденных объектов
        for box in r.boxes:
            cls = model.names[int(box.cls)]
            conf_val = float(box.conf)
            print(f"   {cls}: {conf_val:.2f}")

if __name__ == "__main__":
    # Можно указать путь к изображению, папке или видео
    predict(source="airplane_dataset/images/test")