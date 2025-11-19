from __future__ import annotations

import time
from datetime import datetime

import cv2
from ultralytics import YOLO

from . import config
from .camera import frame_stream, init_camera
from .db import (
    connect,
    create_cat,
    get_centroid,
    get_name,
    init_schema,
    last_seen_recent,
    record_sighting,
    timestamp,
    update_centroid,
)
from .embeddings import cosine_similarity, embed_crop, init_embedder
from .motion import MotionGate
from .notifications import PushoverClient


def main() -> None:
    con = connect()
    init_schema(con)

    yolo = YOLO(config.YOLO_MODEL)
    init_embedder()
    cam = init_camera()
    gate = MotionGate()
    push_client = PushoverClient()
    last_saved: dict[int, float] = {}

    last_id = None
    last_id_time = 0.0
    last_id_score = 0.0
    pending_hits = 0
    pending_time = 0.0
    pending_emb = None

    if config.USE_PREVIEW:
        cv2.namedWindow("CatCam", cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            "CatCam", 900, int(900 * config.MAIN_SIZE[1] / config.MAIN_SIZE[0])
        )

    print("Cat tracker running. Press 'q' to quit.")
    try:
        for full_bgr, lores_bgr in frame_stream(cam):
            if not gate.moving(cv2.cvtColor(full_bgr, cv2.COLOR_BGR2GRAY)):
                if config.USE_PREVIEW:
                    cv2.imshow("CatCam", full_bgr)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if pending_hits and (time.time() - pending_time > config.NEW_CONFIRM_WINDOW):
                    pending_hits = 0
                    pending_emb = None
                time.sleep(0.03)
                continue

            res = yolo.predict(
                source=lores_bgr, imgsz=config.YOLO_IMGSZ, conf=config.YOLO_CONF, verbose=False
            )
            det = res[0]
            boxes = det.boxes
            h_full, w_full = full_bgr.shape[:2]
            h_lo, w_lo = lores_bgr.shape[:2]
            sx, sy = w_full / w_lo, h_full / h_lo

            best = None
            for b in boxes:
                cls = int(b.cls[0])
                name = det.names.get(cls, str(cls))
                if name != "cat":
                    continue
                conf = float(b.conf[0])
                x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().astype(int)
                x1, y1, x2, y2 = int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)
                pad = 8
                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(w_full - 1, x2 + pad)
                y2 = min(h_full - 1, y2 + pad)
                if x2 <= x1 or y2 <= y1:
                    continue
                area = (x2 - x1) * (y2 - y1)
                if best is None or area > best["area"]:
                    best = {"box": (x1, y1, x2, y2), "conf": conf, "area": area}

            if best is None:
                if config.USE_PREVIEW:
                    cv2.imshow("CatCam", full_bgr)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if pending_hits and (time.time() - pending_time > config.NEW_CONFIRM_WINDOW):
                    pending_hits = 0
                    pending_emb = None
                time.sleep(0.03)
                continue

            x1, y1, x2, y2 = best["box"]
            conf = best["conf"]
            cv2.rectangle(full_bgr, (x1, y1), (x2, y2), (40, 220, 40), 2)
            cv2.putText(
                full_bgr,
                f"cat {conf:.2f}",
                (x1, max(22, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (40, 220, 40),
                2,
                cv2.LINE_AA,
            )

            crop = full_bgr[y1:y2, x1:x2].copy()
            emb = embed_crop(crop)

            ids = [r[0] for r in con.execute("SELECT cat_id FROM cats").fetchall()]
            best_id, best_sim = None, -1.0
            for cid in ids:
                centroid = get_centroid(con, cid)
                if centroid is None:
                    continue
                score = cosine_similarity(emb, centroid)
                if last_seen_recent(con, cid):
                    score += config.TEMP_BOOST
                if score > best_sim:
                    best_sim, best_id = score, cid

            now = time.time()
            chosen_id = None

            if best_sim >= config.THRESH_SAME and best_id is not None:
                chosen_id = best_id
            else:
                if (
                    best_id is not None
                    and last_id == best_id
                    and (now - last_id_time) <= config.STICKY_SEC
                    and best_sim >= max(config.REID_LOOSE_FLOOR, last_id_score - config.STICKY_MARGIN)
                ):
                    chosen_id = best_id

            creating_new = False
            if chosen_id is None:
                if (best_sim < config.NEW_CREATE_MAX_SIM) or (best_id is None):
                    if pending_hits == 0 or (now - pending_time) > config.NEW_CONFIRM_WINDOW:
                        pending_hits, pending_time = 1, now
                        pending_emb = emb
                    else:
                        pending_hits += 1
                        pending_time = now
                        if pending_hits >= config.NEW_CREATE_CONFIRM:
                            chosen_id = create_cat(con, rep_path=None)
                            con.execute(
                                "INSERT INTO cat_embeddings(cat_id,emb) VALUES(?,?)",
                                (chosen_id, pending_emb.tobytes()),
                            )
                            update_centroid(con, chosen_id, pending_emb)
                            con.commit()
                            creating_new = True
                            pending_hits = 0
                            pending_emb = None
                else:
                    if best_id is not None:
                        chosen_id = best_id

            if chosen_id is not None:
                con.execute(
                    "INSERT INTO cat_embeddings(cat_id,emb) VALUES(?,?)",
                    (chosen_id, emb.tobytes()),
                )
                update_centroid(con, chosen_id, emb)
                con.commit()

                label = get_name(con, chosen_id)
                cv2.putText(
                    full_bgr,
                    f"{label}  sim {best_sim:.2f}",
                    (x1, max(44, y1 - 28)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (40, 220, 40),
                    2,
                    cv2.LINE_AA,
                )

                do_save = (now - last_saved.get(chosen_id, 0) >= config.SAVE_COOLDOWN_S) or creating_new
                if do_save:
                    out_path = config.CAPTURES / f"{timestamp()}_cat{chosen_id}.jpg"
                    cv2.imwrite(str(out_path), full_bgr)
                    record_sighting(con, chosen_id, conf, str(out_path))
                    last_saved[chosen_id] = now
                    con.execute(
                        "UPDATE cats SET rep_path=COALESCE(rep_path, ?) WHERE cat_id=?",
                        (str(out_path), chosen_id),
                    )
                    con.commit()

                    human_time = datetime.now().strftime("%I:%M %p")
                    push_client.send(
                        "CatCam",
                        f"{label} has appeared at {human_time}.",
                        image_path=str(out_path),
                    )

                last_id, last_id_time, last_id_score = chosen_id, now, best_sim
            else:
                if pending_hits and (now - pending_time > config.NEW_CONFIRM_WINDOW):
                    pending_hits = 0
                    pending_emb = None

            if config.USE_PREVIEW:
                cv2.imshow("CatCam", full_bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        pass
    finally:
        try:
            cam.stop()
        except Exception:
            pass
        if config.USE_PREVIEW:
            cv2.destroyAllWindows()
        con.close()
        print("Stopped.")


__all__ = ["main"]
