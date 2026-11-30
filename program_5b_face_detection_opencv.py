# Program 5b: Face detection using OpenCV (Haar cascade)
# Needs: pip install opencv-python
# Put your image (people.jpg) in the same folder.
import cv2

# Use the cascade bundled with OpenCV; if your install does not include it,
# download haarcascade_frontalface_default.xml and keep it in this folder.
import os
cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
if not os.path.exists(cascade_path):
    cascade_path = 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(cascade_path)
if face_cascade.empty():
    raise FileNotFoundError("Haar cascade XML not found - see the comment above")

img = cv2.imread('people.jpg')
if img is None:
    raise FileNotFoundError("people.jpg not found - check the file name and folder")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
print("Faces detected:", len(faces))

for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)

# cv2.imshow works on a normal PC. In Google Colab use:
#   from google.colab.patches import cv2_imshow
#   cv2_imshow(img)
cv2.imshow('img', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
