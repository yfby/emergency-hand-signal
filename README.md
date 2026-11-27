# Emergency Hand Signal

Detects the "Signal for Help" gesture (thumb tucked in, then fingers folded into a fist) from a video or webcam using MediaPipe hand landmarks.

## Setup

```bash
uv sync
```

## Run

Use the bundled `demo.mp4` (this is the default):

```bash
uv run emergency-hand-signal
```

Or pass any video file explicitly:

```bash
uv run emergency-hand-signal demo.mp4
uv run emergency-hand-signal path/to/your/video.mp4
```

Use the webcam instead of a file:

```bash
uv run emergency-hand-signal 0
```

A window shows the annotated video and the current state. Press **q** to quit; video files also close automatically at the end. When the full gesture is detected, `SIGNAL FOR HELP DETECTED` is printed to the terminal and shown as a red banner.

> Note: MediaPipe is pinned to `0.10.21` because the script uses the legacy `mp.solutions.hands` API, which was removed in newer releases.
