"""
Detects the "Signal for Help" hand gesture from a webcam.

The gesture has two steps, both with the palm facing the camera:
  1. Thumb tucked into the palm, four fingers extended.
  2. Four fingers folded down over the thumb (a fist).

Install:  uv sync
Run:      uv run emergency-hand-signal [video]   (default: demo.mp4, press q to quit)
          uv run emergency-hand-signal 0         (use the webcam instead)
"""

import argparse
import math
import time

import cv2
import mediapipe as mp

# ---- Tunable settings -------------------------------------------------------
MAX_SECONDS_BETWEEN_STEPS = 2.5  # step 2 must follow step 1 within this time
COOLDOWN_SECONDS = 5.0  # ignore repeat triggers for this long
THUMB_TUCK_RATIO = 0.55  # thumb tip to palm distance / palm size
# -----------------------------------------------------------------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

FINGERS = {  # name: (pip index, tip index)
    "index": (6, 8),
    "middle": (10, 12),
    "ring": (14, 16),
    "pinky": (18, 20),
}


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def finger_states(lm):
    """Return (extended, curled) dicts using distance from the wrist,
    so it works whichever way the hand is rotated."""
    wrist = lm[0]
    extended, curled = {}, {}
    for name, (pip, tip) in FINGERS.items():
        d_tip, d_pip = dist(lm[tip], wrist), dist(lm[pip], wrist)
        extended[name] = d_tip > d_pip * 1.1
        curled[name] = d_tip < d_pip
    return extended, curled


def thumb_tucked(lm):
    """Thumb tip sits close to the palm centre (middle-finger knuckle area)."""
    palm_size = dist(lm[0], lm[9]) or 1e-6
    return dist(lm[4], lm[9]) / palm_size < THUMB_TUCK_RATIO


def classify(lm):
    extended, curled = finger_states(lm)
    tucked = thumb_tucked(lm)
    if tucked and all(extended.values()):
        return "TUCKED"  # step 1
    if tucked and all(curled.values()):
        return "CLOSED"  # step 2
    return "OTHER"


def send_alert():
    """Replace this with whatever should happen: SMS, email, webhook, siren..."""
    print("SIGNAL FOR HELP DETECTED")


def main():
    parser = argparse.ArgumentParser(
        description="Detect the Signal for Help gesture in a video or on a webcam."
    )
    parser.add_argument(
        "source",
        nargs="?",
        default="demo.mp4",
        help="path to a video file, or 0 for the webcam (default: demo.mp4)",
    )
    args = parser.parse_args()

    use_webcam = args.source == "0"
    cap = cv2.VideoCapture(0 if use_webcam else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_delay = 1 if use_webcam else max(1, round(1000 / fps))

    step1_time = None
    last_alert = 0.0
    banner_until = 0.0

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if use_webcam:
                frame = cv2.flip(frame, 1)
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            now = time.time()
            state = "NO HAND"

            if result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                state = classify(hand.landmark)

                if state == "TUCKED":
                    step1_time = now
                elif (
                    state == "CLOSED"
                    and step1_time is not None
                    and now - step1_time <= MAX_SECONDS_BETWEEN_STEPS
                    and now - last_alert > COOLDOWN_SECONDS
                ):
                    last_alert = now
                    banner_until = now + 3
                    step1_time = None
                    send_alert()

            cv2.putText(
                frame,
                f"State: {state}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            if now < banner_until:
                cv2.rectangle(frame, (0, 50), (frame.shape[1], 110), (0, 0, 255), -1)
                cv2.putText(
                    frame,
                    "SIGNAL FOR HELP DETECTED",
                    (15, 92),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    (255, 255, 255),
                    3,
                )

            cv2.imshow("Signal for Help detector", frame)
            if cv2.waitKey(frame_delay) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    if not use_webcam:
        print(f"Finished processing {args.source}")


if __name__ == "__main__":
    main()
