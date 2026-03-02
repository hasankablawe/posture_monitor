import cv2
import mediapipe as mp
import numpy as np
import time

# --- Configuration ---
# Ratio: Vertical dist (Nose<->Shoulders) / Horizontal dist (Shoulder<->Shoulder)
# Higher = stricter. 0.3 to 0.5 is usually the "sweet spot" for sitting upright.
POSTURE_RATIO_THRESHOLD = 0.35 

# If nose is in the top X% of the screen, you are leaning too close
LEAN_IN_RATIO = 0.15 

# Seconds to wait before punishing again
PUNISH_COOLDOWN = 2.0 

class PoseSlouchMonitor:
    def __init__(self, ratio_thresh=POSTURE_RATIO_THRESHOLD, lean_ratio=LEAN_IN_RATIO):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.ratio_thresh = ratio_thresh
        self.lean_ratio = lean_ratio
        
        # State management
        self.last_punish_time = 0
        self.bad_posture_start_time = 0
        self.is_bad_posture = False

    def is_valid_point(self, pt):
        return pt is not None and isinstance(pt, np.ndarray) and pt.size == 2 and np.isfinite(pt).all()

    def extract_landmarks(self, landmarks, shape):
        h, w = shape[:2]
        try:
            nose = landmarks[self.mp_pose.PoseLandmark.NOSE]
            l_sh = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            r_sh = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]

            # Convert to numpy arrays (pixel coordinates)
            nose_pt = np.array([nose.x * w, nose.y * h])
            l_pt = np.array([l_sh.x * w, l_sh.y * h])
            r_pt = np.array([r_sh.x * w, r_sh.y * h])

            if all(self.is_valid_point(p) for p in [nose_pt, l_pt, r_pt]):
                return nose_pt, l_pt, r_pt
            return None, None, None
        except Exception as e:
            # Silent fail is usually better in loops, but we can log if needed
            return None, None, None

    def calculate_posture_metrics(self, nose, l_sh, r_sh, img_h):
        # 1. Calculate Shoulder Width (Euclidean distance)
        shoulder_width = np.linalg.norm(l_sh - r_sh)
        
        # 2. Calculate Midpoint between shoulders
        shoulder_mid = (l_sh + r_sh) / 2
        
        # 3. Calculate Vertical Distance (Neck length projected)
        # Note: In images, Y increases downwards. Shoulders (higher Y) - Nose (lower Y)
        vertical_dist = shoulder_mid[1] - nose[1]
        
        # 4. Calculate Ratio (Normalization)
        # This makes the check works even if you sit further away
        posture_ratio = vertical_dist / (shoulder_width + 1e-6) # Avoid div/0
        
        # 5. Check Lean In (Is face too close to camera/top of frame?)
        is_leaning_in = nose[1] < (img_h * self.lean_ratio)
        
        return posture_ratio, is_leaning_in

    def punish(self):
        current_time = time.time()
        if current_time - self.last_punish_time > PUNISH_COOLDOWN:
            print("\a") # Plays a system beep sound (Windows/Linux terminal support varies)
            print(f"[{time.strftime('%H:%M:%S')}] ⚠️  PUNISHMENT: SIT UP STRAIGHT! ⚠️")
            self.last_punish_time = current_time

    def run(self):
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Camera not found.")
            return

        print("Slouch Monitor Running... Press 'q' to quit.")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Convert to RGB for MediaPipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb)
            
            # Default Status
            status_color = (0, 255, 0) # Green
            status_text = "Good Posture"

            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                nose, l_sh, r_sh = self.extract_landmarks(landmarks, frame.shape)
                
                if nose is not None:
                    ratio, leaning = self.calculate_posture_metrics(nose, l_sh, r_sh, frame.shape[0])
                    
                    # Logic Check
                    is_slouching = ratio < self.ratio_thresh
                    
                    if is_slouching or leaning:
                        status_color = (0, 0, 255) # Red
                        self.punish()
                        
                        if is_slouching: status_text = f"SLOUCHING! (Ratio: {ratio:.2f})"
                        if leaning: status_text = "TOO CLOSE!"
                    else:
                        status_text = f"Good: {ratio:.2f}"

                    # --- Visual Feedback ---
                    # Draw Line between shoulders
                    cv2.line(frame, tuple(l_sh.astype(int)), tuple(r_sh.astype(int)), (255, 255, 0), 2)
                    # Draw Line from shoulder mid to nose
                    sh_mid = ((l_sh + r_sh) / 2).astype(int)
                    cv2.line(frame, tuple(sh_mid), tuple(nose.astype(int)), status_color, 2)
                    
                    # Draw Points
                    for pt in [nose, l_sh, r_sh]:
                        cv2.circle(frame, tuple(pt.astype(int)), 5, status_color, -1)

            # Draw UI
            cv2.putText(frame, status_text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                        1, status_color, 2, cv2.LINE_AA)

            cv2.imshow('Posture Monitor', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
