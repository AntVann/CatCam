# CatCam

CatCam is a Raspberry Pi camera pipeline that detects cats in real time, re-identifies recurring visitors, stores sightings in SQLite, and sends optional Pushover alerts with snapshots.  The system is color-locked for consistent Picamera2 imaging, uses YOLOv8 for detection, and extracts MobileNetV3 embeddings to maintain long-lived cat profiles.

## Features

- Picamera2 capture with auto white balance and lores resize path for fast detections.
- YOLOv8 detector plus MobileNetV3 embeddings for re-identification and sticky IDs.
- Motion-gated processing so the Pi idles when nothing moves.
- SQLite database (`cats`, `cat_embeddings`, `sightings`) with EMA centroids.
- Pushover notifications that can include the saved snapshot.
- Configurable thresholds, cooldowns, and push credentials via environment variables or `.secrets.json`.

## Project layout

```
catcam/
├── __init__.py          # exposes catcam.main
├── __main__.py          # enables `python -m catcam`
├── camera.py            # Picamera2 helpers
├── config.py            # paths, thresholds, secrets loading
├── db.py                # sqlite helpers
├── embeddings.py        # MobileNet feature extraction
├── motion.py            # motion gate
├── notifications.py     # Pushover client
└── tracker.py           # main tracking loop
```

## Running

```bash
python -m catcam
```

That command launches the live tracker loop defined in `catcam/tracker.py`.

## Config and secrets

Runtime settings live in `catcam/config.py`.  All values can be overridden via environment variables (e.g. `CATCAM_YOLO_CONF=0.5`).  Sensitive values such as the Pushover user key and app token are read from `.secrets.json`, which is ignored by git.

1. Copy the template and fill in your own keys:

   ```bash
   cp secrets.example.json .secrets.json
   ```

2. Edit `.secrets.json`:

   ```json
   {
     "enable_push": true,
     "pushover_user": "u123...",
     "pushover_token": "a123..."
   }
   ```

You can also set `CATCAM_PUSHOVER_USER`, `CATCAM_PUSHOVER_TOKEN`, and `CATCAM_ENABLE_PUSH` environment variables, which take precedence over the secrets file.

## Notes

- Data directories (`~/catcam/data` and subfolders) are created automatically on import.
- The YOLO model name can be overridden via `CATCAM_YOLO_MODEL`.
