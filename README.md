# Element Hands

A live webcam app that adds animated effects to your hand. OpenCV captures and displays the video, and MediaPipe tracks one hand. Video stays on your computer.

| Gesture | Effect |
| --- | --- |
| Point with your index finger | A layered flame beam with glowing embers follows your aim |
| Closed fist | Faceted ice with a bright rim and sparkling highlights covers your fist |
| Peace sign | Tapered wind arcs and glowing streaks spin around your hand |

## Run on Windows

Use 64-bit Python 3.12. In PowerShell, open this folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

If `python` opens the Microsoft Store, use `py -3.12` or the full path to your Python 3.12 executable in the first command. The app downloads the hand-tracking model on first launch. To download and validate the model without a camera, run `.\.venv\Scripts\python.exe app.py --setup`.

Keep your hand inside the camera view and hold each sign briefly. To aim fire, extend your index finger, curl the others, and point across the camera view. For the peace sign, extend your index and middle fingers and curl the other two. Press **Q** or **Esc** to quit. If your webcam is on a different camera index, add `--camera 1` to the launch command.

## Built with

Python 3.12, OpenCV, MediaPipe Hand Landmarker, NumPy

## Author

**Bhavya Kumawat**, BCA student specialising in AI & ML. [GitHub](https://github.com/bhavya8kumawat)
