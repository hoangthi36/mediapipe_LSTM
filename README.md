# Motion Gesture Recognition (MediaPipe + LSTM)

Distinguishes hand waving from body swaying using sequences of pose landmarks from a webcam.

## Files
- `demo_pose.py`: records pose landmarks
- `lac tay.txt`, `lac nguoi.txt`: hand-waving and body-swaying data
- `train_lstm.py`: trains the LSTM and saves `model.h5`
- `inference_lstm.py`: runs real-time recognition

## Run
```bash
pip install mediapipe opencv-python keras tensorflow pandas numpy scikit-learn
python inference_lstm.py
```
To retrain: `python train_lstm.py`.
