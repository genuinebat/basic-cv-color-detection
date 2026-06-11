import numpy as np
import cv2

DETECTION_SIZE = 1500 

color_ranges = {
    "green": {
        "lower": np.array([50, 52, 72], np.uint8),
        "upper": np.array([70, 255, 255], np.uint8),
    },
    "red": {
        "lower": np.array([150, 87, 111], np.uint8),
        "upper": np.array([170, 255, 255], np.uint8),
    }
}

camera = cv2.VideoCapture(0)

while True:
    ret, frame = camera.read()

    blur = cv2.GaussianBlur(frame, (11, 11), 0 )

    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(hsv, color_ranges["green"]["lower"], color_ranges["green"]["upper"])
    red_mask = cv2.inRange(hsv, color_ranges["red"]["lower"], color_ranges["red"]["upper"])

    green_mask = cv2.erode(green_mask, None, iterations=2)
    green_mask = cv2.dilate(green_mask, None, iterations=2)

    red_mask = cv2.erode(red_mask, None, iterations=2)
    red_mask = cv2.dilate(red_mask, None, iterations=2)

    cont_g, hier_g = cv2.findContours(green_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for p, c in enumerate(cont_g):
        a = cv2.contourArea(c)
        if a > DETECTION_SIZE:
            x, y, w, h = cv2.boundingRect(c)
            frame = cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, "Green Colour", (x,y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0))

    cont_r, hier_r = cv2.findContours(red_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for p, c in enumerate(cont_r):
        a = cv2.contourArea(c)
        if a > DETECTION_SIZE:
            x, y, w, h = cv2.boundingRect(c)
            frame = cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(frame, "Red Colour", (x,y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255))

    cv2.imshow("Color Detection", frame)

    if cv2.waitKey(10) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()