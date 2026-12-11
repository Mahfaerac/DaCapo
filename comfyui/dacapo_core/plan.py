"""Offline steps before any generation: keyframes, who is in each keyframe, and the edit / video prompts.

Rules of the DaCapo release (the VLM runs locally through a ComfyUI CLIP instead of a vLLM server):
1. The pseudo first frame (source frame 0) is always the first keyframe (edited if a target is in it).
2. Decision segments from decider.py (hard cut, scene drift, a new person entering, at most 15 latents); every segment is
   played as 2 s chunks (6 latents), its last chunk takes the remainder.
3. A segment's keyframe (the first frame of its last shot) is compared with the current anchor (thumbnail correlation over
   the background): same shot -> reuse, otherwise a new edit. A new edit is also forced after a new person entered and
   after STALE_SECONDS.
4. An anchor is kept STALE_SECONDS only if the target can be recognized on it (VLM, majority of 3); otherwise the first
   later frame (first frames of the latents) on which the target can be recognized becomes the new anchor. After a hard
   cut the keyframe is the first frame of the new shot; a new edit inside a shot takes the first recognizable frame of its
   chunk.
5. For every keyframe the VLM says which targets are present (a back view or a partly visible person counts), then writes
   the edit prompt (three sections) and the video prompt.
"""
import json
import logging
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from . import decider

FPS = 24.0
CHUNK_LATENTS = 6
FIRST_CHUNK_MIN = 3
STALE_SECONDS = 30
VIDEO_FIXED_PROMPT = "Replace the characters in <Video 1> with <Picture 1>."
log = logging.getLogger("DaCapo")


def pf_to_src(p):
    """Pseudo-first-frame numbering -> source frame (pseudo frame 0 and frame 1 are both source frame 0)."""
    return max(p - 1, 0)


def _json_field(text, key):
    o = json.loads(text[text.find("{"): text.rfind("}") + 1])
    return int(o[key])


def extract_frames(video, frames, out_dir):
    """Save the given frames of `video` as out_dir/f<i>.jpg (quality 92)."""
    import av

    want = sorted(set(frames))
    with av.open(str(video)) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i in want and not (out_dir / f"f{i}.jpg").is_file():
                fr.to_image().save(out_dir / f"f{i}.jpg", quality=92)
            if i >= want[-1]:
                break


def select_keyframes(work, target, vlm, detector):
    out = work / "edit_frames"
    (out / "kf").mkdir(parents=True, exist_ok=True)
    dec_json = out / "decider.json"
    if dec_json.is_file():
        dec = json.loads(dec_json.read_text())
    else:
        dec = decider.decide(work / "full/source_pf.mp4", detector)
        dec_json.write_text(json.dumps(dec))
    thumbs = {int(k): np.asarray(v, dtype=np.float32) for k, v in dec["thumbs"].items()}
    seg_len, seg_why, seg_cand = dec["lengths"], dec["reasons"], dec["cands"]
    same = float(dec["same_corr"])

    chunks = []  # (start latent, length, segment, first chunk of the segment, key frame in pf numbering)
    pos = 1
    for s, (L, cand) in enumerate(zip(seg_len, seg_cand)):
        off = 0
        while off < L:
            n = min(CHUNK_LATENTS, L - off)
            chunks.append((pos + off, n, s, off == 0, cand if off == 0 else 8 * (pos + off) - 7))
            off += n
        pos += L

    W, H = dec["size"]
    boxes = {int(k): [[b[0] / W, b[1] / H, b[2] / W, b[3] / H] for b in v] for k, v in dec["persons"].items()}

    def corr(a, b, after_cut):
        """Background correlation; with too little background: whole frame right after a cut, same shot inside one."""
        m = decider.bg_mask(boxes.get(a, [])) & decider.bg_mask(boxes.get(b, []))
        if m.mean() < float(dec["bg_min"]):
            if not after_cut:
                return 1.0
            m = np.ones(32 * 18, bool)
        x, y = thumbs[a][m], thumbs[b][m]
        x, y = (x - x.mean()) / (x.std() + 1e-6), (y - y.mean()) / (y.std() + 1e-6)
        return float(x @ y) / len(x)

    latent_firsts = [8 * j - 7 for j in range(1, int(dec["latents"]))]
    extract_frames(work / "full/source.mp4", [pf_to_src(p) for p in latent_firsts + list(seg_cand)] + [0], out / "kf")
    question = (f"The target character is: {target}.\n"
                "Can the target's face be seen in this image clearly enough to recognize the person by their facial features "
                "(face turned toward the camera at least partly, eyes, nose and mouth visible, not hidden by hair, hands or objects, "
                "not too small or blurred)? If the target is not in the image, answer 0.\n"
                "Output a single line of JSON only: {\"recognizable\": 0 or 1}")
    rec_cache = {}

    def vote(f):
        im = Image.open(out / "kf" / f"f{f}.jpg")
        for _ in range(4):
            try:
                return _json_field(vlm.chat([im], question, 40), "recognizable") == 1
            except Exception:  # noqa: BLE001
                continue
        return None

    def recognizable(pfs):
        """Is the target recognizable by the face (majority of 3 votes per frame)."""
        for f in sorted({pf_to_src(p) for p in pfs} - set(rec_cache)):
            v = [x for x in (vote(f) for _ in range(3)) if x is not None]
            if not v:
                raise RuntimeError(f"VLM recognizability check failed for frame {f}")
            rec_cache[f] = sum(v) * 2 > len(v)
        return [rec_cache[pf_to_src(p)] for p in pfs]

    def first_recognizable(start, n, from_pf):
        fs = [p for p in (8 * j - 7 for j in range(start, start + n)) if p >= from_pf]
        for p in fs:
            if recognizable([p])[0]:
                return p
        return None

    edits_pf, anchor_of_chunk, rows = [0], [], []
    cur = 0
    for ci, (start, n, s, first, key) in enumerate(chunks):
        row = {"chunk": ci, "start_latent": start, "length": n, "segment": s, "key_frame_pf": key, "anchor_before_pf": cur}
        decision, new_key = ("first" if ci == 0 else "reuse"), None
        if ci > 0 and first:
            after_cut = seg_why[s - 1] == "cut"
            sim, age = corr(key, cur, after_cut), key - cur
            row.update(sim=round(sim, 3), age_s=round(age / FPS, 2), prev_segment_end=seg_why[s - 1])
            if seg_why[s - 1] == "new_person":
                decision = "new:new_person"
            elif sim < same:
                decision = f"new:shot({sim:.2f})"
            elif age >= STALE_SECONDS * FPS:
                decision = "new:stale30s"
            if decision.startswith("new"):
                if after_cut:
                    new_key = key  # the first frame of the new shot
                else:
                    r = key if recognizable([key])[0] else first_recognizable(start, n, key)
                    new_key = r if r is not None else key
        if ci > 0 and decision == "reuse" and not recognizable([cur])[0]:
            r = first_recognizable(start, n, key)
            if r is not None:
                decision, new_key = "new:recognizable", r
        if new_key is not None:
            edits_pf.append(new_key)
            cur = new_key
            row["new_key_pf"] = new_key
        row["anchor_recognizable"] = rec_cache.get(pf_to_src(cur))
        anchor_of_chunk.append(len(edits_pf) - 1)
        row["decision"] = decision
        rows.append(row)
    edits = [pf_to_src(p) for p in edits_pf]
    if len(set(edits)) != len(edits):
        raise RuntimeError(f"duplicate keyframes {edits}")
    lengths = [c[1] for c in chunks]
    first_chunk_of_edit = {}
    for ci, e in enumerate(anchor_of_chunk):
        first_chunk_of_edit.setdefault(e, ci)
    edit_u = [chunks[first_chunk_of_edit[e]][0] if e > 0 else 0 for e in range(len(edits))]
    plan = {"edits": edits, "edits_pf": edits_pf, "edit_u": edit_u, "lengths": lengths, "anchor_of_chunk": anchor_of_chunk,
            "cuts_pf": dec["cuts"], "segments": {"lengths": seg_len, "reasons": seg_why, "cands_pf": seg_cand}, "rows": rows,
            "recognizable": {str(k): v for k, v in sorted(rec_cache.items())}}
    (out / "kf_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1))
    log.info("keyframes (source frames): %s; chunks %s", edits, lengths)
    return plan


def check_targets(work, frames, targets, vlm):
    """For every keyframe and target: is that person in the picture at all. Writes anchors/f<frame>/ (origin.png, ref_<k>.png
    of the targets present, in target order) and targets.jsonl. Judging presence and writing the prompt are separate steps."""
    rows = []
    for frame in frames:
        d = work / "anchors" / f"f{frame}"
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(work / "full/source.mp4"), "-vf", f"select=eq(n\\,{frame})", "-vsync", "0",
                        "-frames:v", "1", str(d / "origin.png")], check=True)
        picture = Image.open(d / "origin.png").convert("RGB")
        present = []
        for k, (description, reference) in enumerate(targets):
            question = (f"Is {description} in this image? Count the person as present if any part of them is visible, whether seen "
                        "from the front, side or back, partly visible, cut off by the frame or out of focus. Answer 0 only if this person "
                        "is not in the image at all. Output a single line of JSON only: {\"present\": 0 or 1}")
            err = None
            for _ in range(4):
                try:
                    ok = _json_field(vlm.chat([picture], question, 40), "present") == 1
                    break
                except Exception as ex:  # noqa: BLE001
                    err = ex
            else:
                raise RuntimeError(f"VLM presence check failed: {err}")
            if ok:
                present.append((k, description, reference))
        for j, (_, _, reference) in enumerate(present):
            Image.open(reference).save(d / f"ref_{j}.png")
        rows.append({"id": f"f{frame}", "frame": frame, "n": len(present), "neg": not present, "targets": [k for k, _, _ in present],
                     "descs": [x for _, x, _ in present], "refs": [str(r) for _, _, r in present], "dir": str(d)})
        log.info("frame %d: targets present %s", frame, [k for k, _, _ in present] or "none")
    (work / "targets.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rows


CAP_REF = ("These images show one character from several views. Describe only the character's appearance in one sentence starting with "
           "\"a\" or \"an\": gender and approximate age, hairstyle and hair color, top, bottom, shoes, accessories, with colors. "
           "Do not describe pose or background.")
CAP_OBS = ("Describe this image as JSON with exactly these keys: \"scene\" (one sentence: setting and shot type; do not mention any person), "
           "\"people\" (a list with one entry for every visible person, ordered left to right; each entry has \"target\" (an integer), \"position\" "
           "(where in the frame), \"appearance\" (gender, approximate age, hairstyle and hair color, clothing with colors, accessories), \"action\" "
           "(pose and action)), \"background\" (background and lighting; do not mention any person). {who} "
           "Describe the appearance of every person, including the targets, exactly as seen. In \"position\" and \"action\", never describe any "
           "person's gender, age, hair, clothing or other appearance, and never use the words he, she, him, her, his, hers, man, woman, men, women, "
           "boy, girl, guy, lady, male or female; when an action involves another person, refer to a person to be replaced as [k] with its number "
           "and to anyone else as \"another person\". Do not mention the numbers anywhere else. If a person to be replaced also appears as "
           "a reflection (in a mirror, window, glass or any other reflective surface), do not list the reflection as a separate person: add to that "
           "person's entry a key \"reflection\" with a short phrase giving only where the reflection is, without any appearance, gender or pronoun "
           "(for example \"also reflected in the mirror on the right\"). Reflections of other people are not listed as separate people "
           "either. Output only JSON.")
CAP_VIS = ("Person {k} in this image ({desc}) will be replaced by another character. Visible appearance of person {k}: \"{src}\". "
           "Full description of the new character: \"{ref}\". Write the new character's appearance as it would be seen in place of person {k}, "
           "in the same style and similar length as the visible appearance above. Describe only what would be visible for that person in this image: "
           "for a back view do not describe the face or facial features; omit body parts and clothing that are hidden or outside the frame. "
           "Do not mention position, pose, action, expression, numbers or any other person. Output only the description on one line.")
CAP_NO_LOWER = (" The lower body of person {k} is not visible in this image: do not mention any trousers, pants, skirt, shorts, socks, shoes, "
                "legs or feet.")
CAP_NO_FACE = " Person {k} is seen from behind: do not mention the face, eyes, glasses, facial hair or any facial feature."
CAP_FACTS = ("For person {k} in this image ({desc}), answer as JSON with two booleans: \"face_visible\" (true if any part of the person's face "
             "is visible to the camera, false if the person is seen from behind or the face is hidden or out of frame) and \"lower_body_visible\" (true "
             "if the person's legs, trousers, skirt or feet below the waist are visible in the frame, false if they are outside the frame or hidden, "
             "e.g. behind a table). Output only JSON.")
CAP_CAT = {"lower": r"\b(barefoot|bare-?foot|bare feet|bare legs|pants|trousers|jeans|shorts|skirts?|leggings|tights|socks|stockings|shoes|sneakers|"
                    r"boots|heels|sandals|loafers|slippers|footwear|feet|foot|legs?|knees?|thighs?|culottes|slacks|joggers|sweatpants)\b",
           "face": r"\b(eyes?|eyebrows?|lips|mouth|nose|beard|mustache|moustache|stubble|freckles|make-?up|glasses|eyeglasses|sunglasses|spectacles|"
                   r"face|facial|smil\w*|cheeks?|goatee|teeth|eyelashes)\b"}
CAP_BACK = re.compile(r"back (is )?(turned )?(to|toward|towards|facing) the (camera|viewer)|from behind|with (their|its) back|facing away|back view|rear view", re.I)
CAP_BAD = re.compile(r"\b(he|she|him|her|his|hers|man|woman|men|women|boy|girl|guy|lady|male|female|gentleman|husband|wife)\b", re.I)


def _flat(x):
    if isinstance(x, dict):
        return ", ".join(f"{v}" for v in x.values() if v and str(v).lower() not in ("none", "n/a"))
    if isinstance(x, list):
        return ", ".join(_flat(v) for v in x)
    return str(x or "").strip()


def _parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def three_sections(o, refs, neg=False, vis=None):
    """Edit prompt with three sections. [k] -> <Person k> in the first section, <Reference k> in the third; the third section is
    the same caption with only the target segments replaced by <Reference k> and the rewritten visible appearance."""
    people = o.get("people") or []
    tags = [p.get("target") if isinstance(p.get("target"), int) else 0 for p in people]
    k_n = len(refs)
    if not neg and sorted(t for t in tags if t) != list(range(1, k_n + 1)):
        return None, "bad_targets"
    scene, bg = _flat(o.get("scene")), _flat(o.get("background"))
    if CAP_BAD.search(scene) or CAP_BAD.search(bg):
        return None, "person_in_scene_bg"
    for p, t in zip(people, tags):
        if CAP_BAD.search(_flat(p.get("action")) or "") or (t and CAP_BAD.search(_flat(p.get("position")) or "")):
            return None, "gender_in_action"
    if not neg:
        tapp = {_flat(p.get("appearance")).rstrip(". ") for p, t in zip(people, tags) if t}
        if any(_flat(p.get("appearance")).rstrip(". ") in tapp for p, t in zip(people, tags) if not t):
            return None, "target_duplicated"

    def fix(s):
        return re.sub(r"\[(\d+)\]", lambda m: f"<Person {int(m.group(1))}>" if (not neg and 1 <= int(m.group(1)) <= k_n) else "another person", s or "")

    if not neg and (vis is None or any(not vis.get(t) for t in tags if t)):
        return None, "vis_missing"
    if not neg:
        def norm(x):
            return re.sub(r"[^a-z0-9]+", " ", x.lower()).strip()

        if any(norm(vis[t]) == norm(_flat(p.get("appearance"))) for p, t in zip(people, tags) if t):
            return None, "vis_copied_src"

    def cap(third):
        parts = [scene]
        for p, t in zip(people, tags):
            app = _flat(p.get("appearance")).rstrip(". ")
            who = app if (not t or neg) else (f"<Reference {t}>, {vis[t].rstrip('. ')}" if third else f"<Person {t}>, {app}")
            act = fix(_flat(p.get("action"))).rstrip(". ")
            if third:
                act = re.sub(r"<Person (\d+)>", r"<Reference \1>", act)
            refl = fix(_flat(p.get("reflection"))).rstrip(". ") if (t and not neg) else ""
            seg = [x for x in (who, _flat(p.get("position")).rstrip(". "), act, refl) if x]
            parts.append(", ".join(seg) + ".")
        parts.append(bg)
        return " ".join(x for x in parts if x)

    defs = [] if neg else [f"<Person {t}>: {_flat(p.get('appearance')).rstrip('. ')}" for p, t in sorted(zip(people, tags), key=lambda z: z[1]) if t]
    para1 = ((", ".join(defs) + ".\n") if defs else "") + cap(False)
    para2 = ", ".join(f"<Reference {k + 1}>: {r.rstrip('.')}" for k, r in enumerate(refs)) + "."
    return "## Source image\n" + para1 + "\n\n## References\n" + para2 + "\n\n## Edited image\n" + cap(True), "ok"


def write_captions(work, rows, vlm, rounds=3):
    """Edit prompt (anchors/f<frame>/prompt.txt) and video prompt (vprompt.txt = the fixed video prompt + the References and
    Edited image sections) of every keyframe (a keyframe without a target gets a caption too: its source frame is the anchor):
      ref    one-sentence appearance of every reference picture;
      obs    JSON observation of the frame; vis: the new character's visible appearance in place of each target;
      fix    rule check of vis (lower body written although not visible; face written for a back view), at most 3 rewrites;
      facts  face / lower body visibility asked on the picture; contradicting vis texts are dropped;
      build  prompt assembly; frames whose prompt could not be built are observed again (at most `rounds` rounds).
    Returns {frame id: status}."""
    def ask(im, text, mt):
        return vlm.chat([im], text, mt)

    C = work / "captions"
    C.mkdir(exist_ok=True)
    pos = [r for r in rows if not r["neg"]]
    refs = {}
    for r in pos:
        for k in range(r["n"]):
            if r["refs"][k] not in refs:
                refs[r["refs"][k]] = ask(Image.open(Path(r["dir"]) / f"ref_{k}.png"), CAP_REF, 160)
    (work / "ref.json").write_text(json.dumps(refs, ensure_ascii=False, indent=1), encoding="utf-8")

    todo, status = {r["id"]: r for r in rows}, {}
    for rnd in range(rounds):
        obs = {}
        for sid, r in todo.items():
            im = Image.open(Path(r["dir"]) / "origin.png").convert("RGB")
            if r["n"]:
                who = (f"{r['n']} person(s) will be replaced, numbered: " + "; ".join(f"person {k + 1} = {d}" for k, d in enumerate(r["descs"]))
                       + ". Set \"target\" to that person's number and 0 for everyone else; each number is used exactly once.")
            else:
                who = "Nobody will be replaced in this image: set \"target\" to 0 for everyone."
            obs[sid] = (_parse_json(ask(im, CAP_OBS.format(who=who), 1400)), im)
        vis = {}
        for sid, (o, im) in obs.items():
            if o is None or todo[sid]["neg"]:
                continue
            for p in o.get("people") or []:
                k = p.get("target")
                if not (isinstance(k, int) and 0 < k <= todo[sid]["n"]):
                    continue
                src = _flat(p.get("appearance")).rstrip(". ")
                posact = _flat(p.get("position")) + " " + _flat(p.get("action"))
                ref, desc = refs[todo[sid]["refs"][k - 1]], todo[sid]["descs"][k - 1]
                t = _visible_appearance(ask, im, k, desc, src, posact, ref)
                if t:
                    vis.setdefault(sid, {})[k] = t
        with (C / f"round{rnd}.jsonl").open("w") as f:
            for sid, (o, _) in obs.items():
                f.write(json.dumps({"id": sid, "obs": o, "vis": vis.get(sid)}, ensure_ascii=False) + "\n")
        retry = {}
        for sid, (o, _) in obs.items():
            r = todo[sid]
            if o is None:
                status[sid] = "obs_parse_failed"
                retry[sid] = r
                continue
            text, why = three_sections(o, [refs[r["refs"][k]] for k in range(r["n"])], neg=r["neg"], vis=vis.get(sid))
            status[sid] = why
            if not text:
                retry[sid] = r
                continue
            d = Path(r["dir"])
            (d / "prompt.txt").write_text(text)
            (d / "vprompt.txt").write_text(VIDEO_FIXED_PROMPT + "\n\n" + text[text.index("## References"):].strip())
        log.info("captions round %d: %d/%d prompts written", rnd, len(todo) - len(retry), len(todo))
        todo = retry
        if not todo:
            break
    (C / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=1))
    return status


def _visible_appearance(ask, im, k, desc, src, posact, ref):
    text = ask(im, CAP_VIS.format(k=k, desc=desc, src=src, ref=ref), 400)
    for attempt in range(4):
        lower = bool(re.search(CAP_CAT["lower"], text, re.I)) and not re.search(CAP_CAT["lower"], src, re.I)
        face = bool(CAP_BACK.search(posact)) and bool(re.search(CAP_CAT["face"], text, re.I))
        if not (lower or face):
            break
        if attempt == 3:
            return None
        extra = (CAP_NO_LOWER if not re.search(CAP_CAT["lower"], src, re.I) else "") + (CAP_NO_FACE if CAP_BACK.search(posact) else "")
        text = ask(im, CAP_VIS.format(k=k, desc=desc, src=src, ref=ref) + extra.format(k=k), 400)
    fact = ask(im, CAP_FACTS.format(k=k, desc=desc), 60)
    fa = re.search(r'"face_visible"\s*:\s*(true|false)', fact)
    lo = re.search(r'"lower_body_visible"\s*:\s*(true|false)', fact)
    if (fa and fa.group(1) == "false" and re.search(CAP_CAT["face"], text, re.I)) or (lo and lo.group(1) == "false" and re.search(CAP_CAT["lower"], text, re.I)):
        return None
    t = text.strip().strip('"').splitlines()[0].strip() if text.strip() else ""
    return t or None


def chunk_plan(plan, rows):
    """Chunk plan for video mode (the release's assemble step). A keyframe is used when it was edited (a target and an edit
    prompt) or has no target but a video prompt (its source frame is the anchor). Every chunk takes the anchor of the last used
    keyframe; the first chunk of a used keyframe takes its video prompt, all others the fixed prompt (-1). A keyframe that is
    not used leaves its chunks on the previous anchor."""
    by_frame = {r["frame"]: r for r in rows}

    def used(e):
        r = by_frame[plan["edits"][e]]
        return (Path(r["dir"]) / ("vprompt.txt" if r["neg"] else "prompt.txt")).is_file()

    if not used(0):
        raise RuntimeError("no prompt could be written for the first keyframe (source frame 0)")
    anchor_of_chunk, prompt_of_chunk, current, seen = [], [], 0, set()
    for e in plan["anchor_of_chunk"]:
        ok = used(e)
        if ok:
            current = e
        anchor_of_chunk.append(current)
        prompt_of_chunk.append(e if ok and e not in seen else -1)
        seen.add(e)
    return {"lengths": plan["lengths"], "edits": plan["edits"], "anchor_of_chunk": anchor_of_chunk, "prompt_of_chunk": prompt_of_chunk,
            "edited": [e for e in range(len(plan["edits"])) if used(e) and not by_frame[plan["edits"][e]]["neg"]],
            "source_anchor": [e for e in range(len(plan["edits"])) if used(e) and by_frame[plan["edits"][e]]["neg"]]}
