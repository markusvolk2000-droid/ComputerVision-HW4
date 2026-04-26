import cv2
from ultralytics import YOLO
from pathlib import Path

def run_webcam():
    # 1. Ищем модель автоматически (как делали раньше)
    possible_paths = [
        "runs/detect/airplane_exp/weights/best.pt",
        "runs/detect/runs/detect/airplane_exp/weights/best.pt",
    ]
    model_path = None
    
    # Сначала ищем по известным путям
    for path in possible_paths:
        if Path(path).exists():
            model_path = path
            break
    
    # Если не нашли, ищем везде в папке runs
    if not model_path:
        for pt in Path("runs").rglob("best.pt"):
            model_path = str(pt)
            break
            
    if not model_path:
        print("❌ Модель best.pt не найдена!")
        return

    print(f"📦 Загрузка модели: {model_path}")
    model = YOLO(model_path)

    # 2. Открываем камеру
    # 0 - это встроенная камера. Если у вас внешняя, попробуйте 1
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Не удалось открыть камеру!")
        return

    print(" Камера запущена. Нажмите 'q' для выхода.")

    # 3. Цикл обработки кадров
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Предсказание на текущем кадре
        # conf=0.3 - порог срабатывания (чем ниже, тем больше ложных срабатываний)
        # imgsz=320 - размер кадра для нейросети (уменьшаем для скорости на CPU)
        results = model.predict(frame, conf=0.4, imgsz=320, verbose=False)

        # Получаем кадр с нарисованными рамками
        # result.plot() сам рисует рамки и подписи
        annotated_frame = results[0].plot()

        # Показываем окно
        cv2.imshow("Airplane Detector", annotated_frame)

        # Ждем нажатия клавиши. Если нажали 'q' - выходим.
        # waitKey(1) нужен, чтобы окно обновлялось
        if cv2.waitKey(1) == ord('q'):
            break

    # 4. Очистка
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Готово.")

if __name__ == "__main__":
    run_webcam()