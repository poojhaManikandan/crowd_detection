import cv2
import os
from ultralytics import YOLO
import supervision as sv
from reid_model import extract_features
from gallery_matcher import match_or_register
from time_logger import log_entry, log_exit

# ── Camera config — change these per camera instance ──────────────────────────
CAM_TYPE  = 'entry'          # 'entry', 'zone', or 'exit'
CAM_LABEL = 'Gate A'         # human-readable name shown in dashboard
VIDEO_SRC = 'crowd_video.mp4'  # file path or rtsp:// URL
# ──────────────────────────────────────────────────────────────────────────────

# Load YOLO model using path relative to this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = YOLO(os.path.join(BASE_DIR, "yolov8n.pt"))

# ByteTrack — local per-camera short-term tracker
tracker = sv.ByteTrack()

# BoxAnnotator created once outside loop (not every frame)
box_annotator = sv.BoxAnnotator()

cap = cv2.VideoCapture(VIDEO_SRC)

# Track which global IDs are currently visible this camera
visible_ids = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect only people (class 0)
    results = model(frame, classes=[0])[0]
    detections = sv.Detections.from_ultralytics(results)
    detections = tracker.update_with_detections(detections)

    current_ids = set()
    labels = []

    for i, (box, tracker_id) in enumerate(
        zip(detections.xyxy, detections.tracker_id)
    ):
        x1, y1, x2, y2 = map(int, box)

        # Crop the person from frame
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        # Get ReID embedding and match to global identity
        embedding = extract_features(crop)
        global_id = match_or_register(embedding)

        current_ids.add(global_id)

        # Log entry when person first appears on this camera
        if global_id not in visible_ids:
            if CAM_TYPE == 'entry':
                log_entry(global_id, CAM_LABEL, CAM_TYPE)
            elif CAM_TYPE == 'exit':
                log_exit(global_id, CAM_LABEL)

        # Show global ID on the video
        labels.append(f"GID {global_id}")

    # Log exit for people who disappeared from frame on exit cam
    if CAM_TYPE == 'exit':
        for gid in visible_ids - current_ids:
            log_exit(gid, CAM_LABEL)

    visible_ids = current_ids

    # Annotate and display
    frame = box_annotator.annotate(
        scene=frame,
        detections=detections,
        labels=labels
    )

    cv2.imshow(f"Camera: {CAM_LABEL}", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()