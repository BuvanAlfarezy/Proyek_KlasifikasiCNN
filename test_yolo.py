from ultralytics import YOLO

# Memuat model YOLO11 Nano
model = YOLO("yolo11n.pt")

# Menampilkan kelas yang bisa dideteksi
print("\nDAFTAR KELAS YOLO:")
print("==================")

for class_id, class_name in model.names.items():
    print(f"{class_id}: {class_name}")

# Menguji deteksi dari webcam
results = model.predict(
    source=0,
    show=True,
    conf=0.35,
    imgsz=320,
    device="cpu"
)
