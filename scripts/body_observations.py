"""What the photos say about the body, for fitting SMPL-X: per photo, MediaPipe Pose's 33 body joints
(pixels + visibility) and a person mask (MediaPipe selfie_multiclass: hair, skin, clothes, glasses).

The segmenter works at 256x256, so the person is cropped first (box around the pose joints, padded) and
the mask pasted back at full resolution. Writes <out>/observations.json, <out>/masks/<photo>.png and
<out>/contact_sheet.jpg (joints and mask outline on every photo) to check by eye.

  python scripts/body_observations.py --images data/input_images --cameras outputs/human_v1/cameras.json -o outputs/body_obs
"""
import argparse
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/"
            "pose_landmarker_heavy.task")
SEG_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/"
           "selfie_multiclass_256x256.tflite")
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
         (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32), (0, 11), (0, 12)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Body joints and person masks in every photo.")
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--cameras", type=Path, required=True, help="cameras.json (which photos to use)")
    ap.add_argument("-o", "--output", type=Path, required=True, help="output folder")
    ap.add_argument("--pose-model", type=Path, default=ROOT / "models" / "pose_landmarker_heavy.task")
    ap.add_argument("--segmenter", type=Path, default=ROOT / "models" / "selfie_multiclass_256x256.tflite")
    args = ap.parse_args()
    for path, url in ((args.pose_model, POSE_URL), (args.segmenter, SEG_URL)):
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, path)

    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(args.pose_model)), num_poses=1))
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(args.segmenter)), output_category_mask=True))

    names = [c["image_name"] for c in json.loads(args.cameras.read_text(encoding="utf-8"))]
    (args.output / "masks").mkdir(parents=True, exist_ok=True)
    obs, thumbs = [], []
    for name in names:
        img = np.ascontiguousarray(np.asarray(Image.open(args.images / name).convert("RGB")))
        H, W = img.shape[:2]
        r = pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
        if not r.pose_landmarks:
            print(f"  no body in {name}")
            continue
        lm = r.pose_landmarks[0]
        kp = np.array([[p.x * W, p.y * H] for p in lm])
        vis = np.array([p.visibility for p in lm])
        # person crop around the joints (pad for hair, hands and feet), square for the 256x256 segmenter
        good = kp[vis > 0.3]
        x0, y0 = good.min(0)
        x1, y1 = good.max(0)
        cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.25
        l, t = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
        rr, bb = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
        crop = np.ascontiguousarray(img[t:bb, l:rr])
        cat = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)).category_mask.numpy_view().squeeze()
        mask = np.zeros((H, W), np.uint8)
        mask[t:bb, l:rr] = (cat > 0).astype(np.uint8) * 255
        # keep the biggest blob (other people in the background)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
        if n > 1:
            mask = ((lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])) * 255).astype(np.uint8)
        cv2.imwrite(str(args.output / "masks" / (Path(name).stem + ".png")), mask)
        obs.append({"image_name": name, "keypoints": kp.tolist(), "visibility": vis.tolist(),
                    "mask": f"masks/{Path(name).stem}.png"})
        # contact sheet tile
        vis_img = img.copy()
        cnt, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis_img, cnt, -1, (0, 255, 255), 4)
        for a, b in BONES:
            if vis[a] > 0.3 and vis[b] > 0.3:
                cv2.line(vis_img, tuple(map(int, kp[a])), tuple(map(int, kp[b])), (255, 0, 0), 5)
        for k in range(33):
            if vis[k] > 0.3:
                cv2.circle(vis_img, tuple(map(int, kp[k])), 7, (0, 255, 0), -1)
        th = cv2.resize(vis_img, (225, 400) if H > W else (400, 225))
        tile = np.full((400, 400, 3), 255, np.uint8)
        tile[:th.shape[0], :th.shape[1]] = th
        thumbs.append(tile)
    seg.close()
    pose.close()
    (args.output / "observations.json").write_text(json.dumps(obs), encoding="utf-8")
    while len(thumbs) % 8:
        thumbs.append(np.full((400, 400, 3), 255, np.uint8))
    sheet = np.vstack([np.hstack(thumbs[i:i + 8]) for i in range(0, len(thumbs), 8)])
    Image.fromarray(sheet).save(args.output / "contact_sheet.jpg", quality=85)
    print(f"body found in {len(obs)} of {len(names)} photos; saved {args.output / 'observations.json'}")


if __name__ == "__main__":
    main()
