from ultralytics import YOLO

def main():
    m = YOLO("yolov8n.pt")
    m.train(data=r"D:\Users\13336\Desktop\个人网站\visdrone\yolo-official\data.yaml",
            epochs=50, imgsz=640, batch=16, device=0, project=r"D:\Users\13336\Desktop\个人网站\visdrone\runs",
            name="visdrone_official", patience=15, workers=2, exist_ok=True)

if __name__ == "__main__":
    main()
