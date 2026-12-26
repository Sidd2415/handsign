import csv
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)
camera = cv2.VideoCapture(0)

fingers = [
    [0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12],
    [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17],
]

while True:
    ok, frame = camera.read()
    if not ok:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(image)
    key = cv2.waitKey(1) & 0xFF

    for hand in result.hand_landmarks:
        h, w, _ = frame.shape
        points = [(int(p.x * w), int(p.y * h)) for p in hand]

        for finger in fingers:
            for a, b in zip(finger, finger[1:]):
                cv2.line(frame, points[a], points[b], (255, 0, 0), 2)
        for point in points:
            cv2.circle(frame, point, 4, (0, 255, 0), -1)

        if key in (ord("0"), ord("1")):
            row = [chr(key)]
            for p in hand:
                row += [p.x, p.y]
            with open("data.csv", "a", newline="") as file:
                csv.writer(file).writerow(row)
            print("Saved", chr(key))

    cv2.imshow("Press q to quit", frame)
    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
