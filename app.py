import argparse
import math
from pathlib import Path
import sys
import time
from urllib.request import urlopen

import cv2
import mediapipe as mp

from effects import Effects


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
WINDOW = "Element Hands"
COLORS = {"FIRE": (80, 175, 255), "ICE": (255, 230, 128), "AIR": (215, 255, 220)}


def download_model():
    if MODEL.is_file():
        return
    print("Downloading the MediaPipe hand model...")
    MODEL.parent.mkdir(exist_ok=True)
    with urlopen(MODEL_URL, timeout=30) as response:
        data = response.read()
    MODEL.write_bytes(data)


def joint_angle(a, b, c):
    first = (a.x - b.x, a.y - b.y, a.z - b.z)
    second = (c.x - b.x, c.y - b.y, c.z - b.z)
    length = math.hypot(*first) * math.hypot(*second)
    if not length:
        return 0
    cosine = sum(x * y for x, y in zip(first, second)) / length
    return math.degrees(math.acos(max(-1, min(1, cosine))))


def recognize(hand):
    angles = [joint_angle(hand[j], hand[j + 1], hand[j + 3]) for j in (5, 9, 13, 17)]
    straight = [angle >= 155 for angle in angles]
    bent = [angle <= 125 for angle in angles]
    if straight[0] and all(bent[1:]):
        return "FIRE"
    if all(bent):
        return "ICE"
    if all(straight[:2]) and all(bent[2:]):
        return "AIR"
    return None


class GestureHold:
    def __init__(self):
        self.candidate = self.active = None
        self.since = 0.0

    def update(self, gesture, now, tracked):
        if not tracked:
            self.candidate = self.active = None
            return None
        if gesture != self.candidate:
            self.candidate = gesture
            self.since = now
        if now - self.since >= 0.16:
            self.active = self.candidate
        return self.active


def draw_interface(frame, element, tracked):
    height, width = frame.shape[:2]
    shade = frame.copy()
    cv2.rectangle(shade, (0, 0), (width, 56), (18, 16, 14), -1)
    cv2.rectangle(shade, (0, height - 45), (width, height), (18, 16, 14), -1)
    cv2.addWeighted(shade, 0.8, frame, 0.2, 0, frame)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "ELEMENT HANDS", (18, 35), font, 0.75, (245, 245, 245), 2, cv2.LINE_AA)
    status = element or ("Hold a gesture" if tracked else "Show one hand")
    status_width = cv2.getTextSize(status, font, 0.58, 1)[0][0]
    cv2.putText(frame, status, (width - status_width - 18, 35), font, 0.58,
                COLORS.get(element, (210, 210, 210)), 1, cv2.LINE_AA)
    for fraction, label, color in (
        (0.02, "Point / Fire", COLORS["FIRE"]),
        (0.27, "Fist / Ice", COLORS["ICE"]),
        (0.45, "Peace sign / Air", COLORS["AIR"]),
        (0.79, "Q / Esc to quit", (205, 205, 205)),
    ):
        cv2.putText(frame, label, (int(width * fraction), height - 16), font,
                    min(0.49, width / 1300), color, 1, cv2.LINE_AA)


def run(camera_index, setup_only):
    download_model()
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    with vision.HandLandmarker.create_from_options(options) as detector:
        if setup_only:
            print("Hand tracking model is ready.")
            return
        camera = cv2.VideoCapture(camera_index)
        try:
            if not camera.isOpened():
                raise RuntimeError(f"Could not open camera {camera_index}. Check camera permissions or try --camera 1.")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            effects = Effects()
            hold = GestureHold()
            start = last_frame = time.monotonic()
            last_timestamp = -1
            fire_aim = None
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("The camera stopped returning frames.")
                now = time.monotonic()
                timestamp = max(last_timestamp + 1, int((now - start) * 1000))
                last_timestamp = timestamp
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)
                tracked = bool(result.hand_landmarks)
                gesture = recognize(result.hand_world_landmarks[0]) if tracked else None
                element = hold.update(gesture, now, tracked)
                dt = now - last_frame
                if element != "FIRE":
                    fire_aim = None
                if tracked and element:
                    height, width = frame.shape[:2]
                    points = [(p.x * width, p.y * height) for p in result.hand_landmarks[0]]
                    palm = [points[i] for i in (0, 5, 9, 13, 17)]
                    center = (sum(x for x, _ in palm) / 5, sum(y for _, y in palm) / 5)
                    size = min(135, max(25, math.dist(points[0], points[9])))
                    if element == "FIRE":
                        tip = points[8]
                        joint = points[6]
                        aim = math.atan2(tip[1] - joint[1], tip[0] - joint[0])
                        if fire_aim is None:
                            fire_aim = aim
                        turn = math.remainder(aim - fire_aim, math.tau)
                        fire_aim += turn * (1 - math.exp(-dt * 24))
                        effects.draw_fire(frame, tip, size, fire_aim, now)
                        effects.emit(element, tip, size, now, dt, aim=fire_aim)
                    elif element == "ICE":
                        effects.draw_ice(frame, points, size, now)
                    else:
                        effects.draw_wind(frame, center, size, now)
                        effects.emit(element, center, size, now, dt)
                effects.draw(frame, dt)
                last_frame = now
                draw_interface(frame, element, tracked)
                cv2.imshow(WINDOW, frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cast elemental effects with your webcam.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--setup", action="store_true", help="Download and validate the model without opening the webcam")
    args = parser.parse_args()
    try:
        run(args.camera, args.setup)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"Element Hands: {error}", file=sys.stderr)
        sys.exit(1)
