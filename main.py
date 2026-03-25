import cv2

# Load Haar cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Load filter image (with transparent background)
sunglasses = cv2.imread("1.jpg", cv2.IMREAD_UNCHANGED)  # Make sure this has alpha channel

# Start webcam
cap = cv2.VideoCapture(0)

def overlay_image(bg, fg, x, y, w, h):
    # Resize filter to face size
    fg = cv2.resize(fg, (w, h))

    # Check if fg has alpha channel
    if fg.shape[2] == 4:
        alpha = fg[:, :, 3] / 255.0  # Use alpha channel
        for c in range(0, 3):
            bg[y:y+h, x:x+w, c] = alpha * fg[:, :, c] + (1 - alpha) * bg[y:y+h, x:x+w, c]
    else:
        # No alpha channel, simple overlay
        bg[y:y+h, x:x+w] = fg[:, :, :3]

    return bg

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Adjust position and size of sunglasses
        sw = w
        sh = int(h * 0.4)  # make filter smaller than face
        sy = y + int(h * 0.2)
        sx = x
        frame = overlay_image(frame, sunglasses, sx, sy, sw, sh)

    cv2.imshow("Face Filter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()