# Driver Drowsiness Detection

## Setup
1. Install dependencies:
   ```bash
   pip install opencv-python dlib imutils scipy pygame
   ```

2. Download the Dlib landmark model:
   - http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
   - Extract and place `shape_predictor_68_face_landmarks.dat` in the project folder.

3. Add your own alarm sound:
   - Place a `.wav` file in the `sounds/` folder (rename to `alarm.wav`).

## Run
```bash
python app.py
```
Press `q` to quit.
