import cv2
import numpy as np
import os

os.makedirs("output", exist_ok=True)

img_path = input('Raw image path: ').strip('"')
img = cv2.imread(img_path)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Perfect crack detection
edges = cv2.Canny(gray, 60, 160)
lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=20, maxLineGap=5)
mask = np.zeros_like(gray)

if lines is not None:
    for line in lines:
        x1,y1,x2,y2 = line[0]
        cv2.line(mask, (x1,y1), (x2,y2), 255, 8)

mask = cv2.dilate(mask, np.ones((5,5), np.uint8), iterations=2)

result = cv2.inpaint(img, mask, 15, cv2.INPAINT_NS)

cv2.imwrite("output/hough_mask.jpg", mask)
cv2.imwrite("output/perfect_inpainting.jpg", result)
print("✅ perfect_inpainting.jpg ready!")
