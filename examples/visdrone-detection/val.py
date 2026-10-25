from ultralytics import YOLO
if __name__ == "__main__":
    m = YOLO(r"D:\Users\13336\Desktop\个人网站\visdrone\runs\visdrone_yolov8n\weights\best.pt")
    r = m.val(data=r"D:\Users\13336\Desktop\个人网站\visdrone\yolo\data.yaml", imgsz=640, batch=16, device=0,
              project=r"D:\Users\13336\Desktop\个人网站\visdrone\runs", name="final_val", exist_ok=True)
    print("mAP50:", round(r.box.map50, 4), "mAP50-95:", round(r.box.map, 4))
    names = r.names
    for i, ap in enumerate(r.box.ap_class_index):
        c = names[ap]
        print(f"{c}: mAP50={r.box.ap50[i]:.3f} mAP50-95={r.box.ap[i]:.3f}")
