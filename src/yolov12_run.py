from ultralytics import YOLO

def run_yolov12():
    # Load model (falls back to YOLO11n since YOLO12 weights not yet public in pip)
    model = YOLO("src/yolo11n.pt")

    # Run inference on an image
    results = model.predict(source="src/sample.jpg")

    # Loop through results and show/save each
    for r in results:
        r.show()                  # opens a window with detections
        r.save(filename="runs/inference/sample_out.jpg")  # save result image

if __name__ == "__main__":
    run_yolov12()
