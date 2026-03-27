"""
Entry camera — Gate A
python run_entry_cam.py
"""
import os, sys, django
from datetime import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'crowd_detection.settings')
django.setup()

import cv2
import supervision as sv
from ultralytics import YOLO
from django.utils import timezone
from detection.reid_model import extract_features
from detection.gallery_matcher import match_or_register
from detection.time_logger import log_entry
from detection.models import Visit, Person

CAM_TYPE  = 'entry'
CAM_LABEL = 'Gate A'
VIDEO_SRC = os.path.join(os.path.dirname(__file__), 'detection', 'crd.mp4')

print(f"[INFO] Starting Entry Camera: {CAM_LABEL}")
print(f"[INFO] Video source: {VIDEO_SRC}")

# Use your trained weights (e.g., best.pt) instead of the default yolov8n.pt
model           = YOLO(os.path.join(os.path.dirname(__file__), 'detection', 'yolov8n.pt'))
tracker         = sv.ByteTrack()
box_annotator   = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

cap = cv2.VideoCapture(VIDEO_SRC)
if not cap.isOpened():
    print("[ERROR] Cannot open video.")
    sys.exit(1)

visible_ids = set()
frame_count = 0

# Local cache: global_id → entry_time  (avoids DB query every frame)
entry_time_cache = {}

# Map local tracker ID -> global Re-ID
tracker_to_global = {}


def get_label(global_id: int) -> str:
    """GID | entry time | elapsed — uses local cache, no DB hit per frame."""
    now = timezone.now()
    if global_id in entry_time_cache:
        entry_time = entry_time_cache[global_id]
        elapsed    = (now - entry_time).total_seconds()
        mins       = int(elapsed // 60)
        secs       = int(elapsed % 60)
        entry_str  = entry_time.strftime("%H:%M:%S")
        return f"GID {global_id} | {entry_str} | {mins}m{secs}s"
    return f"GID {global_id}"


while True:
    ret, frame = cap.read()
    if not ret:
        print("[INFO] Video ended.")
        break

    frame_count += 1
    # Process every 5th frame — good balance between speed and accuracy
    if frame_count % 5 != 0:
        continue

    results    = model(frame, classes=[0], verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)
    detections = tracker.update_with_detections(detections)

    current_ids = set()
    labels      = []

    for box, tracker_id in zip(detections.xyxy, detections.tracker_id):
        x1, y1, x2, y2 = map(int, box)
        
        # Link ByteTrack ID to Global ID
        if tracker_id in tracker_to_global:
            global_id = tracker_to_global[tracker_id]
        else:
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            embedding = extract_features(crop)
            if embedding is None:
                continue
            
            global_id = match_or_register(embedding)
            tracker_to_global[tracker_id] = global_id

        current_ids.add(global_id)

        # Only log + cache on first appearance
        if global_id not in visible_ids:
            log_entry(global_id, CAM_LABEL, CAM_TYPE)
            entry_time_cache[global_id] = timezone.now()

        labels.append(get_label(global_id))

    visible_ids = current_ids

    annotated = box_annotator.annotate(scene=frame.copy(), detections=detections)
    annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

    cv2.putText(annotated,
        f"Entry: {CAM_LABEL} | People inside: {len(current_ids)}",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)

    cv2.imshow(f"[ENTRY] {CAM_LABEL}", annotated)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] Entry camera stopped.")