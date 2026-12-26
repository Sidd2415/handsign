import cv2

camera = cv2.VideoCapture(0)

while True:
    ok, frame = camera.read()
    if not ok:
        print("Camera not working")
        break
    cv2.imshow("Press q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()