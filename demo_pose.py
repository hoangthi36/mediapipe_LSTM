from asyncore import write

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pandas as pd

# =====================================================
# KHỞI TẠO POSE LANDMARKER (API MỚI)
# =====================================================
# Cấu hình base options - trỏ tới file model .task
base_options = python.BaseOptions(
    model_asset_path='pose_landmarker_lite.task'
)

# Cấu hình options cho PoseLandmarker
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=False  # Không cần mask phân vùng
)

# Khởi tạo landmarker từ options
landmarker = vision.PoseLandmarker.create_from_options(options)

# =====================================================
# DANH SÁCH LƯU TỌA ĐỘ LANDMARKS THEO THỜI GIAN
# =====================================================
lm_list = []
#lay mau , co the thay nhan
label = "lac nguoi"
no_of_frames = 60

# =====================================================
# CÁC ĐƯỜNG NỐI GIỮA CÁC ĐIỂM KHỚP (POSE CONNECTIONS)
# Dùng để vẽ skeleton lên ảnh
# =====================================================
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),       # Mặt trái
    (0, 4), (4, 5), (5, 6), (6, 8),       # Mặt phải
    (9, 10),                               # Miệng
    (11, 12),                              # Vai
    (11, 13), (13, 15),                    # Tay trái
    (12, 14), (14, 16),                    # Tay phải
    (11, 23), (12, 24),                    # Thân trên
    (23, 24),                              # Hông
    (23, 25), (25, 27), (27, 29), (29, 31),# Chân trái
    (24, 26), (26, 28), (28, 30), (30, 32) # Chân phải
]


# =====================================================
# HÀM: LẤY TỌA ĐỘ LANDMARKS TẠI MỖI FRAME
# Trả về list chứa [x, y, z, visibility] của 33 điểm
# =====================================================
def make_landmarks_timestep(detection_result):
    c_lm = []
    for lm in detection_result.pose_landmarks[0]:  # Lấy người đầu tiên
        c_lm.append(lm.x)
        c_lm.append(lm.y)
        c_lm.append(lm.z)
        # Một số phiên bản mediapipe mới không có visibility
        c_lm.append(lm.visibility if hasattr(lm, 'visibility') else 0)
    return c_lm


# =====================================================
# HÀM: VẼ SKELETON LÊN ẢNH
#ve bang tay khong co cong cu ho tro
# Vẽ các điểm khớp (circle) và đường nối (line)
# =====================================================
def draw_landmark_on_image(frame, detection_result):
    # Lấy kích thước ảnh
    h, w, _ = frame.shape

    # Lấy danh sách landmarks của người đầu tiên
    landmarks = detection_result.pose_landmarks[0]

    # --- Vẽ đường nối giữa các điểm khớp ---
    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            # Chuyển tọa độ chuẩn hóa [0,1] sang pixel
            x1 = int(landmarks[start_idx].x * w)
            y1 = int(landmarks[start_idx].y * h)
            x2 = int(landmarks[end_idx].x * w)
            y2 = int(landmarks[end_idx].y * h)
            # Vẽ đường thẳng màu xanh lá
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # --- Vẽ điểm tròn tại mỗi khớp --- ( khong doi)
    if detection_result.pose_landmarks:
        landmarks = detection_result.pose_landmarks[0]  # lấy người đầu tiên

        for id, lm in enumerate(landmarks):
            h, w, c = frame.shape
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

    return frame


# =====================================================
# MỞ WEBCAM
# =====================================================
cam = cv2.VideoCapture(0)

# =====================================================
# VÒNG LẶP CHÍNH - ĐỌC FRAME VÀ NHẬN DIỆN POSE
# =====================================================
# train voi 600 frame
while len(lm_list) <= no_of_frames:
    ret, frame = cam.read()

    if ret:
        # --- Chuyển BGR (OpenCV) sang RGB (MediaPipe yêu cầu) ---
        frameRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # --- Đóng gói ảnh thành định dạng MediaPipe Image ---
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frameRGB
        )

        # --- Nhận diện pose từ ảnh ---
        results = landmarker.detect(mp_image)

        # --- Nếu phát hiện được khung xương ---
        if results.pose_landmarks:
            # Ghi nhận thông số khung xương vào danh sách
            lm = make_landmarks_timestep(results)
            lm_list.append(lm)

            # Vẽ khung xương lên ảnh
            frame = draw_landmark_on_image(frame, results)

        # --- Hiển thị ảnh ra cửa sổ ---
        cv2.imshow('frame', frame)

        # --- Nhấn 'q' để thoát ---
        if cv2.waitKey(1) == ord('q'):
            break
#neu du frame thi ghi vao file csv
df = pd.DataFrame(lm_list)
df.to_csv(label+".txt")

# =====================================================
# GIẢI PHÓNG TÀI NGUYÊN
# =====================================================
cam.release()
cv2.destroyAllWindows()

# In ra số frame đã ghi nhận được
print(f"Tổng số frame đã ghi nhận: {len(lm_list)}")