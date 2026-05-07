import cv2
import mediapipe.python.solutions.pose as mp_pose
import mediapipe.python.solutions.drawing_utils as mp_drawing
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

def calculate_angle(a, b, c):
    """Calculates the interior 2D angle (0 to 180 degrees) between three points."""
    a = np.array(a) 
    b = np.array(b) 
    c = np.array(c) 
    
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    
    if angle > 180.0:
        angle = 360.0 - angle
    return angle

def apply_clahe(frame):
    """Applies CLAHE to enhance edge contrast in low-lighting/blurry conditions."""
    # Convert to LAB color space
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to L-channel (Lightness)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    
    # Merge and convert back to BGR
    limg = cv2.merge((cl,a,b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_video_path = os.path.join(script_dir, 'input.mp4')
    output_video_path = os.path.join(script_dir, 'annotated_shot.mp4')
    output_csv_path = os.path.join(script_dir, 'kinematic_data.csv')
    output_plot_path = os.path.join(script_dir, 'elbow_angle_plot.png')

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file at {input_video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = int(fps) if fps > 0 else 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # We drop the confidence extremely low to let CLAHE do the heavy lifting
    pose = mp_pose.Pose(min_detection_confidence=0.2, min_tracking_confidence=0.2)
    kinematic_data = []
    frame_number = 0

    # --- INITIALIZE DYNAMIC TRACKER ---
    ret, first_frame = cap.read()
    if not ret:
        print("Error reading first frame.")
        return

    print("\n--- ACTION REQUIRED ---")
    print("1. A window has opened. Draw a box tightly around the SHOOTER.")
    print("2. Press SPACE or ENTER to confirm.")
    print("3. If you mess up, press 'c' to clear and redraw.")
    
    bbox = cv2.selectROI("Select Shooter (Press SPACE to confirm)", first_frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Select Shooter (Press SPACE to confirm)")

    # Initialize OpenCV CSRT Tracker (highly accurate for humans)
    try:
        tracker = cv2.TrackerCSRT_create()
    except AttributeError:
        # Fallback for some OpenCV versions
        tracker = cv2.legacy.TrackerCSRT_create()
        
    tracker.init(first_frame, bbox)

    print("Tracking initialized. Processing video...")

    # Process first frame manually since we already pulled it from the cap
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0) 

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break 
            
        frame_number += 1
        time_seconds = frame_number / fps
        
        # --- PRE-PROCESSING PIPELINE ---
        
        # 1. Update Dynamic Tracker
        success, box = tracker.update(frame)
        
        # Create a completely black canvas
        ai_vision = np.zeros_like(frame)
        
        if success:
            x, y, w, h = [int(v) for v in box]
            
            # Ensure boundaries don't crash the script if player leaves frame
            x, y = max(0, x), max(0, y)
            w, h = min(width - x, w), min(height - y, h)
            
            # 2. Extract the tracked ROI and apply Contrast Enhancement (CLAHE)
            roi = frame[y:y+h, x:x+w]
            enhanced_roi = apply_clahe(roi)
            
            # Paste the enhanced, isolated player back onto the black canvas
            ai_vision[y:y+h, x:x+w] = enhanced_roi
            
            # Draw a faint blue box to show the tracker is working on the final output
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 1)

        # Convert the processed "ai_vision" to RGB for MediaPipe
        image_rgb = cv2.cvtColor(ai_vision, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False 
        
        # Perform Pose Detection on the heavily pre-processed frame
        results = pose.process(image_rgb)
        
        elbow_angle = np.nan
        
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            try:
                shoulder_lm = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
                elbow_lm = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW]
                wrist_lm = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]

                shoulder = [shoulder_lm.x * width, shoulder_lm.y * height]
                elbow =    [elbow_lm.x * width,    elbow_lm.y * height]
                wrist =    [wrist_lm.x * width,    wrist_lm.y * height]
                
                if all(lm.visibility > 0.1 for lm in [shoulder_lm, elbow_lm, wrist_lm]):
                    elbow_angle = calculate_angle(shoulder, elbow, wrist)
                    cv2.putText(frame, f"{int(elbow_angle)}deg", (int(elbow[0]) + 10, int(elbow[1])), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            except Exception:
                pass

            mp_drawing.draw_landmarks(
                frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2), 
                mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
            )

        kinematic_data.append({
            'Frame_Number': frame_number,
            'Time_Seconds': time_seconds,
            'Elbow_Angle': elbow_angle
        })
        out.write(frame)

    cap.release()
    out.release()
    pose.close()

    df = pd.DataFrame(kinematic_data)
    df.to_csv(output_csv_path, index=False)
    
    plot_df = df.dropna(subset=['Elbow_Angle'])
    plt.figure(figsize=(10, 6))
    plt.plot(plot_df['Time_Seconds'], plot_df['Elbow_Angle'], 'b-o', markersize=3)
    plt.title('Free Throw Kinematics: Elbow Angle')
    plt.xlabel('Time (Seconds)')
    plt.ylabel('Elbow Angle (Degrees)')
    plt.grid(True)
    plt.savefig(output_plot_path)
    
    print(f"Finished! Files saved in: {script_dir}")

if __name__ == "__main__":
    main()