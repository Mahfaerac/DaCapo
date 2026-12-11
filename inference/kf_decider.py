"""Decision segments for the full keyframe rule (called by dacapo.py; run it with a Python that has OpenCV and boxmot).

Rules:
- Hard cut: HSV histogram distance between adjacent frames > CUT and > CUT_RATIO x the median of the last 2 s. The latent
  that contains a cut always starts a new segment.
- Scene drift: thumbnail correlation between a latent's first frame and the segment's reference frame (its first frame,
  or the first frame after the cut) < SAME_CORR, once the segment has at least MIN_SOFT latents. Only the background is
  compared: thumbnail cells covered by a person box in either frame are left out (no drift is judged when fewer than
  BG_MIN of the cells remain).
- A new person enters: person boxes (yolo26n, class 0, at least PERSON_MIN of the frame height; boxes inside a larger
  box of the same person are removed). The number of people grows and the extra box overlaps no box of the reference
  frame (IoU < 0.3). Boxes are used rather than faces, so a person who turns round is not counted as a new person.
- Maximum length MAX; when the next hard boundary is within MAX + FIRST_MIN, the span is split evenly.
Anchor reuse (thumbnail correlation, the 30 s limit, recognizability) is decided in dacapo.py together with the VLM.

The input is WORK/full/source_pf.mp4 (frame 0 repeated once in front, the pseudo first frame); only the first
8 (latents - 1) + 1 frames are read. Only the frames that are needed are kept in memory.
Output JSON: frames_used, latents, cuts, lengths / reasons (decision segments), cands (keyframe candidates per segment,
pseudo-first-frame numbering), thumbs {frame: 32x18 normalized grey thumbnail}.

Usage: python kf_decider.py <source_pf.mp4> <out.json>"""
import json
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import torch
from boxmot.detectors import create_detector
from boxmot.detectors.config import resolve_detector_spec
from boxmot.structures import Frame
from dataclasses import replace

MAX, FIRST_MIN, MIN_SOFT = 15, 3, 3
CUT, CUT_RATIO = 0.25, 6.0
SAME_CORR = 0.5
PERSON_MIN = 0.2  # person boxes lower than this fraction of the frame height are ignored (far background people)
BG_MIN = 0.25  # minimum fraction of thumbnail cells left after masking people to judge drift


def hist(frame):
    small = cv2.resize(frame, (160, 88), interpolation=cv2.INTER_AREA)
    h = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return h / h.sum()


def thumb(frame):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


CELL_X = (np.arange(32 * 18) % 32 + 0.5) / 32
CELL_Y = (np.arange(32 * 18) // 32 + 0.5) / 18


def bg_mask(boxes_n):
    """Thumbnail cells not covered by any person box (boxes normalized to [0, 1])."""
    m = np.ones(32 * 18, bool)
    for x0, y0, x1, y1 in boxes_n:
        m &= ~((CELL_X >= x0) & (CELL_X <= x1) & (CELL_Y >= y0) & (CELL_Y <= y1))
    return m


def corr_bg(ta, tb, ba, bb):
    """Correlation of two 32x18 grey thumbnails over the background cells of both (people masked); None if too little is left."""
    m = bg_mask(ba) & bg_mask(bb)
    if m.mean() < BG_MIN:
        return None
    a, b = ta[m], tb[m]
    a = (a - a.mean()) / (a.std() + 1e-6)
    b = (b - b.mean()) / (b.std() + 1e-6)
    return float(a @ b) / len(a)


def dist(a, b):
    return float(1.0 - np.minimum(a, b).sum())


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def latent_start(i):
    return 0 if i == 0 else 8 * i - 7


def even_split(n):
    k = -(-n // MAX)
    return [n // k + (1 if j < n % k else 0) for j in range(k)]


def probe(src):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,nb_read_frames",
                          "-of", "json", src], capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"]), int(s["nb_read_frames"])


def main():
    src, out = sys.argv[1], sys.argv[2]
    det = create_detector(replace(resolve_detector_spec("yolo26n", geometry="aabb")[0], device="cpu"))
    w, h, n_all = probe(src)
    latents = (n_all - 1) // 8 + 1
    used = 8 * (latents - 1) + 1
    t0 = time.perf_counter()
    proc = subprocess.Popen([shutil.which("ffmpeg") or "ffmpeg", "-nostdin", "-v", "error", "-i", src, "-frames:v", str(used), "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, bufsize=w * h * 3 * 4)
    keep, thumbs, d, cuts, cut_latents = {}, {}, [0.0], [], {}
    prev_h = None
    for i in range(used):
        buf = proc.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            raise SystemExit(f"read {i} of {used} frames")
        f = cv2.cvtColor(np.frombuffer(buf, np.uint8).reshape(h, w, 3), cv2.COLOR_RGB2BGR)
        hi = hist(f)
        if i >= 1:
            d.append(dist(hi, prev_h))
            med = float(np.median(d[max(1, i - 48):i]))
            if d[i] > CUT and d[i] > CUT_RATIO * max(med, 1e-3):  # hard cut (streaming: current frame and the median of the last 2 s)
                cuts.append(i)
                j = (i + 7) // 8
                if 1 <= j < latents:
                    cut_latents[j] = i
        prev_h = hi
        if i == 0 or i % 8 == 1 or (cuts and cuts[-1] == i):
            keep[i] = f
            thumbs[i] = thumb(f)
    proc.stdout.close()
    proc.wait()
    t_read = time.perf_counter() - t0
    height = h

    def first_after_cut(j, length=1):  # keyframe of a chunk = first frame of its last clip (the chunk's first frame if it has one clip)
        f = latent_start(j)
        inside = [c for c in cuts if f < c <= 8 * (j + length - 1)]
        return max(inside) if inside else f

    person_cache = {}

    def persons(i):
        """Person boxes (pixels) of a kept frame, yolo26n class 0, at least PERSON_MIN of the frame height."""
        if i not in person_cache:
            rgb = cv2.cvtColor(keep[i], cv2.COLOR_BGR2RGB)
            fr = Frame(image=torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).contiguous(), sample_id=str(i), sequence_id="s",
                       frame_index=i, timestamp_s=0.0, source_uri="x")
            r = det.predict([fr])[0]
            r = r.select(r.class_ids == 0)
            bs = [[float(v) for v in b] for b in r.geometry.values.cpu().numpy() if (b[3] - b[1]) >= PERSON_MIN * height]
            # one person per box: drop a box that overlaps a larger box of the same frame (IoU > 0.3) or lies mostly inside it
            # (for example one crouching person boxed twice, or a hand boxed inside a frame-filling selfie)
            bs.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
            kept = []
            for b in bs:
                area = (b[2] - b[0]) * (b[3] - b[1])
                inside = lambda o: max(0.0, min(b[2], o[2]) - max(b[0], o[0])) * max(0.0, min(b[3], o[3]) - max(b[1], o[1])) / (area + 1e-9)  # noqa: E731
                if all(iou(b, o) <= 0.3 and inside(o) <= 0.5 for o in kept):
                    kept.append(b)
            person_cache[i] = kept
        return person_cache[i]

    def norm(bs):
        return [[b[0] / w, b[1] / h, b[2] / w, b[3] / h] for b in bs]

    def sim(a, b):
        return corr_bg(thumbs[a], thumbs[b], norm(persons(a)), norm(persons(b)))

    t1 = time.perf_counter()
    lengths, reasons = [], []
    pos = 1
    while pos < latents:
        lo = FIRST_MIN if not lengths else 1
        hard = [j for j in sorted(cut_latents) if pos + lo <= j] + [latents]
        nxt = hard[0]
        if nxt - pos <= MAX + FIRST_MIN:  # the next hard boundary is within the look-ahead
            parts = even_split(nxt - pos) if nxt - pos > MAX else [nxt - pos]
            why = "cut" if nxt < latents else "end"
            for idx, p in enumerate(parts):
                lengths.append(p)
                reasons.append(why if idx == len(parts) - 1 else "split")
                pos += p
            continue
        ref_frame = first_after_cut(pos) if lengths else 0
        ref_people = persons(ref_frame)
        end, why = pos + MAX, "max"
        for j in range(pos + max(lo, MIN_SOFT), pos + MAX):
            f = latent_start(j)
            c = sim(f, ref_frame)
            if c is not None and c < SAME_CORR:
                end, why = j, "drift"
                break
            now = persons(f)
            if len(now) > len(ref_people) and any(all(iou(b, r) < 0.3 for r in ref_people) for b in now):
                end, why = j, "new_person"
                break
        lengths.append(end - pos)
        reasons.append(why)
        pos = end
    cands, start = [0], 1 + lengths[0]
    for k in range(1, len(lengths)):
        cands.append(first_after_cut(start, lengths[k]))
        start += lengths[k]
    t_dec = time.perf_counter() - t1
    for f in set(cands) | {latent_start(j) for j in range(latents)}:  # background masks for the anchor comparison in dacapo.py
        persons(f)
    json.dump({"frames_used": used, "latents": latents, "cuts": cuts, "lengths": lengths, "reasons": reasons, "cands": cands,
               "same_corr": SAME_CORR, "bg_min": BG_MIN, "size": [w, h],
               "thumbs": {str(k): [round(float(x), 3) for x in v] for k, v in thumbs.items()},
               "persons": {str(k): [[round(v, 1) for v in b] for b in bs] for k, bs in person_cache.items()},
               "timing_s": {"read_hist": round(t_read, 2), "decide": round(t_dec, 2), "person_calls": len(person_cache)}}, open(out, "w"))
    print(f"latents {latents}, frames_used {used}, cuts {cuts}; segments {lengths} {reasons}; cands {cands}; "
          f"read {t_read:.1f}s decide {t_dec:.1f}s ({len(person_cache)} person calls)", flush=True)


if __name__ == "__main__":
    main()
