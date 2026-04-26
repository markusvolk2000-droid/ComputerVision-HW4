import os
import shutil
import random
from pathlib import Path

def prepare_dataset(raw_images_dir: str, output_dir: str = "airplane_dataset",
                    train_ratio: float = 0.7, val_ratio: float = 0.2, test_ratio: float = 0.1):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, "Сумма ratios должна быть 1.0"
    
    out = Path(output_dir)
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    images = [f for f in Path(raw_images_dir).iterdir() 
              if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not images:
        raise ValueError(f"В папке '{raw_images_dir}' не найдено изображений (jpg/png)")
        
    random.seed(42)
    random.shuffle(images)

    n = len(images)
    t_end = int(n * train_ratio)
    v_end = t_end + int(n * val_ratio)

    splits = {
        "train": images[:t_end],
        "val":   images[t_end:v_end],
        "test":  images[v_end:]
    }

    for split, imgs in splits.items():
        for img in imgs:
            shutil.copy(img, out / "images" / split / img.name)
            # Создаём пустой файл разметки (вы заполните его позже)
            (out / "labels" / split / f"{img.stem}.txt").touch()

    # Генерируем dataset.yaml
    yaml_path = out / "dataset.yaml"
    yaml_path.write_text(f"""path: {out.resolve()}
train: images/train
val: images/val
test: images/test

names:
  0: airplane
""")
    print(f"✅ Датасет готов в '{output_dir}'.")
    print("📌 Теперь разместите YOLO-разметку в папках labels/train, labels/val, labels/test")
    print("   Формат каждой строки: 0 x_center y_center width height (нормализовано к 0..1)")

if __name__ == "__main__":
    # Укажите путь к папке с вашими сырыми фото
    RAW_IMAGES = "./raw_photos"  
    prepare_dataset(RAW_IMAGES)