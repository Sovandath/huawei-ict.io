import cv2
from ultralytics import YOLO

model = YOLO("yolo11s.pt")

camera = cv2.VideoCapture(0)

while True:
    ret, frame = camera.read()
    
    if not ret:
        break
    small_frame = cv2.resize(frame, (640, 480))
    result = model(small_frame, verbose=False)
    
    plot_frame = result[0].plot()
    
    cv2.imshow("Yolo", plot_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
camera.release()
cv2.destroyAllWindows()