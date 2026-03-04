from ultralytics import YOLO
import cv2
import os
import time
import csv
from datetime import datetime
import matplotlib.pyplot as plt

model = YOLO("runs/detect/train/weights/best.pt")
cap = cv2.VideoCapture(0)

if not os.path.exists("violations"):
    os.makedirs("violations")
csv_file = "violations/violations_log.csv"
if not os.path.exists(csv_file):
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Date", "Time", "Violation Type"])

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("violations/output_video.mp4", fourcc, 20.0, (640, 480))

violation_count = 0
violation_stats = {}
last_capture_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    alert = False
    detected_types = []

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            if label in ["NO-Hardhat", "NO-Mask", "NO-Safety Vest"]:
                alert = True
                detected_types.append(label)

                if label not in violation_stats:
                    violation_stats[label] = 0
                violation_stats[label] += 1

    annotated_frame = results[0].plot()

    if alert:
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H-%M-%S")

        cv2.putText(
            annotated_frame,
            "ALERT: SAFETY VIOLATION!",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

        current_time = time.time()
        if current_time - last_capture_time > 3:
            violation_count += 1
            filename = f"violations/violation_{date_str}_{time_str}.jpg"
            cv2.imwrite(filename, frame)

            # 📝 Écrire dans CSV
            with open(csv_file, mode='a', newline='') as file:
                writer = csv.writer(file)
                for vtype in detected_types:
                    writer.writerow([date_str, time_str, vtype])

            print(f"Saved: {filename}")
            last_capture_time = current_time

    cv2.putText(
        annotated_frame,
        f"Total Violations: {violation_count}",
        (50, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )
    cv2.imshow("Safety Monitoring", annotated_frame)

    out.write(annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
out.release()
cv2.destroyAllWindows()
if violation_stats:
    plt.bar(violation_stats.keys(), violation_stats.values())
    plt.title("Violation Statistics")
    plt.xlabel("Violation Type")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("violations/violation_stats.png")
    plt.show()