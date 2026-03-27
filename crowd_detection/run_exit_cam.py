"""
Exit camera — Gate B
python run_exit_cam.py
"""
import os, sys, django, time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'crowd_detection.settings')
django.setup()

import cv2
import supervision as sv
from ultralytics import YOLO
from django.utils import timezone
from detection.reid_model import extract_features
from detection.gallery_matcher import match_or_register
from detection.time_logger import log_exit
from detection.models import Visit, Person

CAM_TYPE  = 'exit'
CAM_LABEL = 'Gate B'
VIDEO_SRC = os.path.join(os.path.dirname(__file__), 'detection', 'crd.mp4')
DELAY_SECONDS = 15

print(f"[INFO] Exit camera starts in {DELAY_SECONDS}s (simulating time spent inside)...")
time.sleep(DELAY_SECONDS)
print(f"[INFO] Starting Exit Camera: {CAM_LABEL}")

# Use your trained weights (e.g., best.pt) instead of the default yolov8n.pt
model           = YOLO(os.path.join(os.path.dirname(__file__), 'detection', 'yolov8n.pt'))
tracker         = sv.ByteTrack()
box_annotator   = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

cap = cv2.VideoCapture(VIDEO_SRC)
if not cap.isOpened():
    print("[ERROR] Cannot open video.")
    sys.exit(1)

visible_ids      = set()
frame_count      = 0
entry_time_cache = {}   # global_id → entry_time fetched from DB once

# Map local tracker ID -> global Re-ID
tracker_to_global = {}


def get_entry_time(global_id: int):
    """Fetch entry time from DB once, then cache it."""
    if global_id not in entry_time_cache:
        try:
            person = Person.objects.get(global_id=global_id)
            visit  = Visit.objects.filter(
                person=person
            ).order_by('-entry_time').first()
            if visit and visit.entry_time:
                entry_time_cache[global_id] = visit.entry_time
        except Exception:
            pass
    return entry_time_cache.get(global_id)


def get_label(global_id: int) -> str:
    now        = timezone.now()
    entry_time = get_entry_time(global_id)
    if entry_time:
        elapsed   = (now - entry_time).total_seconds()
        mins      = int(elapsed // 60)
        secs      = int(elapsed % 60)
        entry_str = entry_time.strftime("%H:%M:%S")
        overstay  = " OVERSTAY!" if elapsed > 1800 else ""
        return f"GID {global_id} | {entry_str} | {mins}m{secs}s{overstay}"
    return f"GID {global_id} | exiting"


while True:
    ret, frame = cap.read()
    if not ret:
        print("[INFO] Video ended — logging remaining people as exited.")
        for gid in visible_ids:
            log_exit(gid, CAM_LABEL)
        break

    frame_count += 1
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

        # Log exit on appearance
        if global_id not in visible_ids:
            log_exit(global_id, CAM_LABEL)

        labels.append(get_label(global_id))

    # Also log exit for people who left the exit cam frame (optional fallback)
    for gid in visible_ids.difference(current_ids):
        # Check if they haven't been logged yet, though they probably have on appearance.
        log_exit(gid, CAM_LABEL)

    visible_ids = current_ids

    annotated = box_annotator.annotate(scene=frame.copy(), detections=detections)
    annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

    cv2.putText(annotated,
        f"Exit: {CAM_LABEL} | Exiting: {len(current_ids)}",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)

    cv2.imshow(f"[EXIT] {CAM_LABEL}", annotated)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] Exit camera stopped.")