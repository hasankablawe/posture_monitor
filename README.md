# PostureGuard 🧍‍♂️🛡️

PostureGuard is a real-time computer vision application that monitors your sitting posture and alerts you when you slouch or lean too close to the screen.

Using **MediaPipe** for pose detection and **OpenCV** for rendering, PostureGuard calculates the ratio between your shoulder width and the vertical distance from your shoulders to your nose. It provides visual and auditory feedback to help you maintain a healthy posture while working.

## 🚀 Features
- **Real-time Posture Tracking:** Uses your webcam to track your shoulders and nose.
- **Slouch Detection:** Calculates a dynamic posture ratio that works even if you move closer or further from the camera.
- **Lean-in Detection:** Warns you if your face is too close to the screen.
- **Visual Feedback:** Displays a clean UI over your webcam feed indicating your posture status.
- **Auditory Alerts:** Plays a system beep if you maintain bad posture for too long.

## 🛠️ Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/PostureGuard.git
   cd PostureGuard
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🎮 Usage

Run the main application script:

```bash
python main.py
```

Press `q` while focused on the video window to quit the application.

## 🧠 How it Works
1. **Shoulder Width:** The Euclidean distance between your left and right shoulders.
2. **Vertical Distance:** The distance from the midpoint of your shoulders up to your nose.
3. **Posture Ratio:** `Vertical Distance / Shoulder Width`. A healthy posture typically has a ratio between `0.3` and `0.5`, depending on your camera angle.
