import cv2
import pandas as pd
from ultralytics import YOLO
import supervision as sv

# -----------------------------
# Load YOLO Model
# -----------------------------
model = YOLO("yolov8n.pt")

# -----------------------------
# Video Path
# -----------------------------
video_path = r"D:\DS_PRACTICE\29-06-2026\yolomodel\video\vehiclecount.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Cannot open video")
    exit()

# -----------------------------
# ByteTrack Tracker
# -----------------------------
tracker = sv.ByteTrack()

# -----------------------------
# Vehicle Classes
# -----------------------------
vehicle_classes = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# Store counted IDs
counted_ids = set()

# Store counts
counts = {
    "Car": 0,
    "Bus": 0,
    "Truck": 0,
    "Motorcycle": 0,
    "Bicycle": 0
}

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # -----------------------------
    # YOLO Detection
    # -----------------------------
    results = model(frame, verbose=False)[0]

    detections = sv.Detections.from_ultralytics(results)

    # Keep only vehicles
    mask = [
        class_id in vehicle_classes
        for class_id in detections.class_id
    ]

    detections = detections[mask]

    # -----------------------------
    # Tracking
    # -----------------------------
    detections = tracker.update_with_detections(detections)

    # -----------------------------
    # Draw Boxes
    # -----------------------------
    for box, class_id, tracker_id in zip(
            detections.xyxy,
            detections.class_id,
            detections.tracker_id):

        x1, y1, x2, y2 = map(int, box)

        label = vehicle_classes[class_id]

        # Count only once
        if tracker_id not in counted_ids:
            counted_ids.add(tracker_id)
            counts[label] += 1

        cv2.rectangle(frame,
                      (x1, y1),
                      (x2, y2),
                      (0,255,0),
                      2)

        cv2.putText(frame,
                    f"{label} ID:{tracker_id}",
                    (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,0),
                    2)

    # -----------------------------
    # Display Counts
    # -----------------------------
    y = 30

    for key, value in counts.items():

        cv2.putText(frame,
                    f"{key}: {value}",
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255,0,0),
                    2)

        y += 35

    cv2.imshow("Vehicle Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# -----------------------------
# Save CSV
# -----------------------------
df = pd.DataFrame(
    counts.items(),
    columns=["Vehicle", "Unique Count"]
)

df.to_csv("vehicle_count.csv", index=False)

print(df)
print("\nCSV Saved Successfully!")