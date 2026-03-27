from celery import shared_task
import cv2
import os
import supervision as sv
from ultralytics import YOLO
from .reid_model import extract_features
from .gallery_matcher import match_or_register
from .time_logger import log_entry, log_exit


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@shared_task(bind=True)
def process_camera(self, source: str, cam_type: str, cam_label: str):
    """
    Long-running Celery task that opens a video/RTSP source,
    runs YOLO detection + ByteTrack + ReID on every frame,
    and logs entry/exit times to the database.

    source   : file path or rtsp:// URL
    cam_type : 'entry', 'zone', or 'exit'
    cam_label: human-readable camera name e.g. 'Gate A'
    """
    model = YOLO(os.path.join(BASE_DIR, "yolov8n.pt"))
    tracker = sv.ByteTrack()
    box_annotator = sv.BoxAnnotator()

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video source: {source}")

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

        for box, tracker_id in zip(detections.xyxy, detections.tracker_id):
            x1, y1, x2, y2 = map(int, box)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            embedding = extract_features(crop)
            global_id = match_or_register(embedding)
            current_ids.add(global_id)

            # Log when newly visible on this camera
            if global_id not in visible_ids:
                if cam_type == 'entry':
                    log_entry(global_id, cam_label, cam_type)
                elif cam_type == 'exit':
                    log_exit(global_id, cam_label)

        # Log exit for people who left frame on exit cam
        if cam_type == 'exit':
            for gid in visible_ids - current_ids:
                log_exit(gid, cam_label)

        visible_ids = current_ids

    cap.release()
    return f"Finished processing camera: {cam_label}"