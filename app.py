
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import av
import queue
import threading
import time

from pathlib import Path
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
from ultralytics import YOLO

# ==========================================
# KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Klasifikasi Sampah CNN",
    page_icon=":material/recycling:",
    layout="wide"
)

# ==========================================
# KONFIGURASI MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "final_custom_cnn.keras"
YOLO_MODEL_PATH = BASE_DIR / "yolo11n.pt"

IMG_HEIGHT = 128
IMG_WIDTH = 128

CLASS_NAMES = ["O", "R"]
CONFIDENCE_THRESHOLD = 0.70

YOLO_CONFIDENCE = 0.35
YOLO_IMAGE_SIZE = 320

CLASS_LABELS = {
    "O": "Organic",
    "R": "Recyclable"
}


YOLO_ALLOWED_CLASSES = [
    # Kemasan dan wadah yang berpotensi didaur ulang
    "bottle",
    "cup",
    "wine glass",
    "bowl",

    # Bahan pangan organik
    "banana",
    "apple",
    "orange",
    "broccoli",
    "carrot",

    # Makanan
    "sandwich",
    "hot dog",
    "pizza",
    "donut",
    "cake",

    # Produk berbahan kertas
    "book",
]


# ==========================================
# MEMUAT MODEL CNN
# ==========================================

@st.cache_resource
def load_cnn_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

@st.cache_resource
def load_yolo_model():
    detector = YOLO(str(YOLO_MODEL_PATH))
    return detector


try:
    model = load_cnn_model()
    detector = load_yolo_model()

    st.success("Model CNN dan YOLO berhasil dimuat.")

except Exception as error:
    st.error(f"Gagal memuat model: {error}")
    st.stop()
    

# ==========================================
# FUNGSI KLASIFIKASI CROP CNN
# ==========================================

def classify_waste_crop(crop):

    if crop is None or crop.size == 0:
        return "Objek Tidak Dikenali", 0.0

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    image = tf.convert_to_tensor(rgb)
    image = tf.image.convert_image_dtype(image, tf.float32)

    image = tf.image.resize_with_pad(
        image,
        target_height=IMG_HEIGHT,
        target_width=IMG_WIDTH
    )

    image = tf.expand_dims(image, axis=0)

    prediction = model(
        image,
        training=False
    ).numpy()[0]

    predicted_index = np.argmax(prediction)
    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(prediction[predicted_index])

    label = CLASS_LABELS[predicted_class]

    return label, confidence


# ==========================================
# FUNGSI KLASIFIKASI GAMBAR UPLOAD CNN
# ==========================================

def classify_uploaded_image(image):

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image_tensor = tf.convert_to_tensor(rgb)

    image_tensor = tf.image.convert_image_dtype(
        image_tensor,
        tf.float32
    )

    image_tensor = tf.image.resize_with_pad(
        image_tensor,
        target_height=IMG_HEIGHT,
        target_width=IMG_WIDTH
    )

    image_tensor = tf.expand_dims(
        image_tensor,
        axis=0
    )

    prediction = model(
        image_tensor,
        training=False
    ).numpy()[0]

    predicted_index = np.argmax(prediction)

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(prediction[predicted_index])

    label = CLASS_LABELS[predicted_class]

    return label, confidence


# ==========================================
# WEBCAM VIDEO PROCESSOR
# ==========================================

class WasteVideoProcessor(VideoProcessorBase):

    def __init__(self):

        self.last_detections = []

        self.frame_queue = queue.Queue(maxsize=1)
        self.result_lock = threading.Lock()

        self.inference_thread = threading.Thread(
            target=self.inference_worker,
            daemon=True
        )

        self.inference_thread.start()

    def inference_worker(self):

        last_inference = 0.0

        while True:

            try:
                img = self.frame_queue.get(timeout=1)

            except queue.Empty:
                continue

            current_time = time.monotonic()

            if current_time - last_inference < 0.33:
                continue

            last_inference = current_time

            try:

                results = detector.predict(
                    source=img,
                    conf=YOLO_CONFIDENCE,
                    imgsz=YOLO_IMAGE_SIZE,
                    device="cpu",
                    verbose=False
                )

                detections = []

                for result in results:

                    for box in result.boxes:

                        class_id = int(box.cls[0])
                        object_name = detector.names[class_id]

                        if object_name not in YOLO_ALLOWED_CLASSES:
                            continue

                        x1, y1, x2, y2 = map(
                            int,
                            box.xyxy[0].tolist()
                        )

                        height, width = img.shape[:2]

                        x1 = max(0, min(x1, width))
                        y1 = max(0, min(y1, height))
                        x2 = max(0, min(x2, width))
                        y2 = max(0, min(y2, height))

                        if x2 <= x1 or y2 <= y1:
                            continue

                        crop = img[y1:y2, x1:x2]

                        label, confidence = classify_waste_crop(crop)

                        detections.append({
                            "box": (x1, y1, x2, y2),
                            "object_name": object_name,
                            "label": label,
                            "confidence": confidence
                        })

                with self.result_lock:
                    self.last_detections = detections

            except Exception as error:
                print(f"Detection error: {error}")

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        try:
            self.frame_queue.put_nowait(img.copy())

        except queue.Full:

            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass

            try:
                self.frame_queue.put_nowait(img.copy())
            except queue.Full:
                pass

        with self.result_lock:
            detections = list(self.last_detections)

        for detection in detections:

            x1, y1, x2, y2 = detection["box"]

            object_name = detection["object_name"]
            label = detection["label"]
            confidence = detection["confidence"]

            text = (
                f"{object_name} | {label} "
                f"({confidence * 100:.1f}%)"
            )

            cv2.rectangle(
                img,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                img,
                text,
                (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        return av.VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )



# ==========================================
# TAMPILAN UTAMA
# ==========================================

st.title("Klasifikasi Jenis Sampah")
st.write(
    "Sistem klasifikasi sampah berbasis citra digital "
    "menggunakan Convolutional Neural Network (CNN)."
)

st.divider()

# INFORMASI MODEL

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model", "CNN")

with col2:
    st.metric("Ukuran Input", "128 × 128")

with col3:
    st.metric("Jumlah Kelas", "2")

st.divider()


# ==========================================
# TAB FITUR APLIKASI
# ==========================================

tab_camera, tab_upload = st.tabs([
    ":material/photo_camera: Deteksi Kamera",
    ":material/upload_file: Upload Gambar"
])


# ==========================================
# TAB DETEKSI KAMERA
# ==========================================


with tab_camera:

    st.subheader("Pemindaian Sampah Real-Time")

    st.write(
        "Aktifkan kamera untuk memindai sampah secara langsung. "
        "Arahkan kamera pada objek sampah."
    )

    webrtc_streamer(
        key="waste-classification",
        video_processor_factory=WasteVideoProcessor,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {"ideal": 15, "max": 15}
            },
            "audio": False
        },
        async_processing=True
    )




# ==========================================
# TAB UPLOAD GAMBAR
# ==========================================

with tab_upload:

    st.subheader("Klasifikasi Sampah dari Gambar")

    st.write(
        "Unggah gambar yang berisi satu objek sampah "
        "untuk mengklasifikasikannya ke dalam kategori Organic "
        "atau Recyclable."
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        file_bytes = np.asarray(
            bytearray(uploaded_file.read()),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if image is not None:

            st.image(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                caption="Gambar yang diunggah",
                use_container_width=True
            )

            if st.button(
                "Mulai Klasifikasi",
                type="primary",
                icon=":material/search:"
            ):

                with st.spinner(
                    "Sedang mengklasifikasikan gambar..."
                ):

                    label, confidence = classify_uploaded_image(image)

                st.subheader("Hasil Klasifikasi")

                st.success("Prediksi klasifikasi berhasil dilakukan.")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Kategori Sampah",
                        label
                    )

                with col2:
                    st.metric(
                        "Confidence",
                        f"{confidence * 100:.2f}%"
                    )

        else:

            st.error(
                "Gambar gagal dibaca. Silakan unggah gambar lain."
            )
