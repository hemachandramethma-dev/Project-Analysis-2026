import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# 1. LOAD VIDEO
# ==============================

video_path = r"4iii.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error opening video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
print("FPS:", fps)

# ==============================
# 2. DEFINE ROI (Tailored to your video size 478x850)
# ==============================

roi_x1 = 140
roi_x2 = 350
roi_y1 = 280
roi_y2 = 660

positions = []
times = []

frame_count = 0

# ==============================
# 3. PROCESS VIDEO
# ==============================

while True:
    ret, frame = cap.read()
    if not ret:
        break

    roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # White threshold tuned for your lighting
    lower_white = np.array([0, 0, 100])
    upper_white = np.array([160, 60, 255])

    mask = cv2.inRange(hsv, lower_white, upper_white)

    # Remove noise
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)

        if cv2.contourArea(largest) > 300:
            x, y, w, h = cv2.boundingRect(largest)
            center_y = y + h // 2

            # Draw tracking
            cv2.rectangle(roi, (x,y), (x+w,y+h), (0,0,255), 2)
            cv2.circle(roi, (x+w//2, center_y), 5, (255,0,0), -1)

            # Store position
            current_time = frame_count / fps
            positions.append(center_y)
            times.append(current_time)

    # Draw ROI
    cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (0,255,0), 2)

    cv2.imshow("Tracking", frame)
    cv2.imshow("Mask", mask)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

    frame_count += 1

cap.release()
cv2.destroyAllWindows()

# ==============================
# 4. POST PROCESSING
# ==============================

positions = np.array(positions)
times = np.array(times)

if len(positions) < 5:
    print("Not enough data detected")
    exit()

# Convert pixel displacement to meters
# IMPORTANT: Measure real distance manually between two known pixel points
# Example: If 700 pixels = 0.5 meters
real_distance_m = 0.063   # <-- CHANGE THIS after measuring
pixel_distance = max(positions) - min(positions)

scale = real_distance_m / pixel_distance
positions_m = (positions - positions[0]) * scale

# ==============================
# 5. VELOCITY & ACCELERATION
# ==============================

# Quadratic fit: s = at^2 + bt + c
coeffs = np.polyfit(times, positions_m, 2)

a_estimated = 2 * coeffs[0]

# Velocity from derivative
velocity = np.gradient(positions_m, times)

# Acceleration from derivative
acceleration = np.gradient(velocity, times)

print("\n===== RESULTS =====")
print("Estimated Acceleration (m/s^2):", a_estimated)

# ==============================
# 6. PLOTS
# ==============================

plt.figure()
plt.plot(times, positions_m)
plt.title("Position vs Time")
plt.xlabel("Time (s)")
plt.ylabel("Position (m)")
plt.show()

plt.figure()
plt.plot(times, velocity)
plt.title("Velocity vs Time")
plt.xlabel("Time (s)")
plt.ylabel("Velocity (m/s)")
plt.show()

#plt.figure()
#plt.plot(times, acceleration)
#plt.title("Acceleration vs Time")
#lt.xlabel("Time (s)")
#plt.ylabel("Acceleration (m/s^2)")
#plt.show()