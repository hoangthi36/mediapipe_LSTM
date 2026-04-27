import threading
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import keras

# =====================================================
# KHỞI TẠO POSE LANDMARKER (API MỚI)
# =====================================================
base_options = python.BaseOptions(
    model_asset_path='pose_landmarker_lite.task'
)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=False
)

landmarker = vision.PoseLandmarker.create_from_options(options)

# =====================================================
# LOAD MODEL
# =====================================================
model = keras.models.load_model('model.h5')

# =====================================================
# BIẾN
# =====================================================
lm_list = []
label = "..."
warmup_frames = 60
n_time_steps = 10
i = 0

# =====================================================
# CONNECTIONS
# =====================================================
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (30, 32)
]

# =====================================================
# LANDMARK
# =====================================================
def make_landmarks_timestep(results):
    c_lm = []
    for lm in results.pose_landmarks[0]:
        c_lm.append(lm.x)
        c_lm.append(lm.y)
        c_lm.append(lm.z)
        c_lm.append(lm.visibility if hasattr(lm, 'visibility') else 0)
    return c_lm

# =====================================================
# DRAW SKELETON
# =====================================================
def draw_landmark_on_image(frame, results):
    h, w, _ = frame.shape
    landmarks = results.pose_landmarks[0]

    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            x1 = int(landmarks[start_idx].x * w)
            y1 = int(landmarks[start_idx].y * h)
            x2 = int(landmarks[end_idx].x * w)
            y2 = int(landmarks[end_idx].y * h)
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

    return frame

# =====================================================
# DRAW LABEL
# =====================================================
def draw_class_on_image(frame, label):
    cv2.putText(frame, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)
    return frame

# =====================================================
# PREDICT
# =====================================================
def detect(model, lm_list):
    global label

    lm_list = np.array(lm_list)
    lm_list = np.expand_dims(lm_list, axis=0)

    results = model.predict(lm_list, verbose=0)

    if results[0][0] > 0.5:
        label = "lac nguoi"
    else:
        label = "lac tay"

# =====================================================
# WEBCAM
# =====================================================
cam = cv2.VideoCapture(0)

while True:
    success, frame = cam.read()
    if not success:
        break

    i += 1

    # --- MediaPipe NEW API ---
    frameRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=frameRGB
    )

    results = landmarker.detect(mp_image)

    if i > warmup_frames:
        if results.pose_landmarks:

            lm = make_landmarks_timestep(results)
            lm_list.append(lm)

            # đủ 10 frame -> predict
            if len(lm_list) == n_time_steps:
                t1 = threading.Thread(
                    target=detect,
                    args=(model, lm_list.copy())  # FIX thread bug
                )
                t1.start()
                lm_list = []

            frame = draw_landmark_on_image(frame, results)

        frame = draw_class_on_image(frame, label)

    cv2.imshow("frame", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()