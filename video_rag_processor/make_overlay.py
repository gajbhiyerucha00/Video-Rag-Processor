"""Draw Phase 4 track IDs and Phase 5 events on the video, to check the results by eye.

python make_overlay.py VIDEO.mp4 TRAJECTORIES.json EVENTS.json OUT.mp4
"""
import json
import sys

import cv2

video, traj_path, events_path, out_path = sys.argv[1:5]
tracks = json.load(open(traj_path, encoding="utf-8"))["tracks"]
events = json.load(open(events_path, encoding="utf-8"))["items"]

obs = {}                                            # frame -> [(track_id, bbox)]
for t in tracks:
    for p in t["trajectory"]:
        obs.setdefault(p["frame_index"], []).append((t["track_id"], p["bbox"]))
by_track = {}
for e in events:
    by_track.setdefault(e["track_id"], []).append(e)

COLORS = {"stopping": (0, 0, 255), "stationary": (0, 165, 255), "straight_movement": (0, 200, 0),
          "left_turn": (255, 0, 0), "right_turn": (255, 0, 255), "u_turn": (255, 255, 0),
          "direction_change": (0, 255, 255)}

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)
w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

last_f, last_boxes, f = -999, [], 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if f in obs:
        last_f, last_boxes = f, obs[f]
    boxes = last_boxes if f - last_f <= 3 else []   # tracking ran every few frames: hold the box briefly
    for tid, (x1, y1, x2, y2) in boxes:
        active = [e["event_type"] for e in by_track.get(tid, []) if e["start_frame"] <= f <= e["end_frame"]]
        label = active[0] if active else ""
        color = COLORS.get(label, (200, 200, 200))
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(frame, f"{tid} {label}", (int(x1), max(12, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.putText(frame, f"t={f / fps:6.2f}s  frame {f}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2, cv2.LINE_AA)
    out.write(frame)
    f += 1
cap.release()
out.release()
print("written:", out_path)