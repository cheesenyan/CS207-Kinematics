# 2D Kinematic Analysis of Basketball Free Throws

## Project Overview
This repository contains a standalone Python pipeline (`main_kinematics.py`) designed to extract robust 2D kinematics from variable-quality broadcast video. The system processes a basketball free throw, tracks the player's shooting arm, and calculates the dynamic interior elbow angle across the kinetic chain (gather, flexion, extension, follow-through).

To mitigate the inherent limitations of single-camera markerless pose estimation (e.g., multi-subject interference, low contrast, motion blur), this script utilizes a multi-modal pre-processing pipeline:
1. **Dynamic ROI Isolation:** Utilizes OpenCV's `TrackerCSRT` to isolate the shooter and eliminate background noise.
2. **Contrast Enhancement:** Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) in the LAB color space to force edge contrast on low-fidelity footage.
3. **Deep Learning Pose Extraction:** Leverages Google's `MediaPipe Pose` on a sterilized "black canvas" to accurately map joint coordinates.

## Directory Structure
Ensure your folder contains the following files before execution:
* `main_kinematics.py` (The main execution script)
* `requirements.txt` (List of required Python libraries)
* `input.mp4` (Your raw broadcast video file)

## Environment Setup
This script was developed and tested using Python 3.12. It is highly recommended to run this within an isolated virtual environment to prevent library conflicts with MediaPipe's C++ bindings.

1. **Create a virtual environment:**
   ```bash
   python -m venv venv

2. **Activate the virtual environment:

Windows: 
   ```bash
   .\venv\Scripts\activate

Mac/Linux: 
   source venv/bin/activate

3. **Install dependencies:

   ```Bash
pip install -r requirements.txt
Execution Instructions
Run the script from your terminal:

   ```Bash
python main_kinematics.py


⚠️ CRITICAL: Interactive Tracking Step
Because this script uses dynamic Region-of-Interest (ROI) tracking to prevent the AI from tracking background players, it requires manual initialization on the first frame.

When you run the script, a GUI window will immediately pop up showing the first frame of the video.

Use your mouse to click and drag a tight bounding box around the shooter.

Press the SPACEBAR or ENTER to confirm the selection.

The script will close the window and process the rest of the video automatically.

Outputs Generated
Upon completion, the script will generate three files in the same directory:

annotated_shot.mp4: The output video with the tracked skeletal connections and real-time dynamic elbow angle (in degrees) overlaid on the player.

kinematic_data.csv: The raw data output containing Frame_Number, Time_Seconds, and the calculated Elbow_Angle for every frame.

elbow_angle_plot.png: A Matplotlib graph charting Time (X-axis) vs. Elbow Angle (Y-axis), visualizing the biomechanical phases of the shot.

Known Limitations
2D Parallax Error: This system projects 3D biomechanics onto a 2D Cartesian plane. If the player's shooting arm is not perfectly perpendicular (90 degrees) to the camera lens, the visual distance between joints compresses, resulting in a mathematically accurate but physically compressed 2D angle.

Self-Occlusion: The system cannot track geometry physically blocked from the camera lens (e.g., rear-quarter camera angles where the torso obscures the arm). In cases of total occlusion, the script defaults to NaN outputs to preserve data integrity rather than hallucinating joint coordinates.