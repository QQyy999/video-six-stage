#!/usr/bin/env python3
"""Make a video "watchable and listenable" for a model that only reads text + images.

Usage:
  python3 analyze_video.py VIDEO|直链URL -o OUT_DIR [--scene 0.3] [--max-frames 120]
                           [--transcribe] [--whisper-model small]

Writes into OUT_DIR:
  analysis.json   全部数据（给拉片页和后续脚本用）
  analysis.md     人读摘要：基础参数、切点、镜头时长、运动峰值、拍点/BPM、声画对齐、建议先看哪些图
  timeline.png    一张总览图：音频波形+起音点 / 画面运动能量 / 切点(红线)
  frames/*.jpg    关键帧（切点后、运动峰值、均匀采样）
  sheets/*.jpg    带时间码和帧号的接触表，每张 20 帧，按时间顺序

What it measures (all from the file itself, no AI):
  - ffprobe 参数: 时长、帧率、分辨率、码率、有无音轨
  - 切点: ffmpeg scene score
  - 运动能量曲线: 相邻帧灰度差（反映速度、缓动、重击点）
  - 重复帧: 一拍二/一拍三的动画节奏，或掉帧/卡顿
  - 音频: 波形、起音点(spectral flux)、BPM 估计、静音段
  - 声画对齐: 强起音点 ↔ 最近的切点/运动峰值，偏移多少帧
Requires: ffmpeg/ffprobe, numpy, Pillow. Optional: faster-whisper (--transcribe).
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys

import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover
    Image = None


# ----------------------------------------------------------------- input (本地文件 或 直链在线读取)
UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) AppleWebKit/605.1.15 "
      "(KHTML, like Gecko) Version/16.0 Mobile/15E148 Safari/604.1")


def is_url(path):
    return str(path).startswith(("http://", "https://"))


def ua(path):
    """在线直链：ffmpeg/ffprobe 带上 UA 直接读流，不落盘；本地文件：无额外参数。"""
    return ["-user_agent", UA] if is_url(path) else []


def inp(path):
    return ua(path) + ["-i", path]


# ----------------------------------------------------------------- helpers
def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def fr(x):
    try:
        n, d = x.split("/")
        return float(n) / float(d) if float(d) else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def tc(t):
    m, s = divmod(max(t, 0), 60)
    return f"{int(m):02d}:{s:06.3f}"


def font(size=14):
    if Image is None:
        return None
    for p in ["/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
              "C:/Windows/Fonts/consola.ttf"]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:  # noqa: BLE001
                pass
    return ImageFont.load_default()


# ----------------------------------------------------------------- probe
def probe(path):
    r = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", *ua(path), path])
    d = json.loads(r.stdout or "{}")
    if not d.get("streams"):
        sys.exit(f"ffprobe 读不了这个文件: {path}")
    v = next((s for s in d["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in d["streams"] if s["codec_type"] == "audio"), None)
    if v is None:
        sys.exit("没有视频轨")
    fps = fr(v.get("avg_frame_rate", "0/1")) or fr(v.get("r_frame_rate", "0/1")) or 30.0
    dur = float(d["format"].get("duration") or v.get("duration") or 0)
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if abs(rot) in (90, 270):
        w, h = h, w
    return {
        "file": path if is_url(path) else os.path.abspath(path),
        "duration": round(dur, 3),
        "fps": round(fps, 3),
        "width": w,
        "height": h,
        "nb_frames": int(v.get("nb_frames") or 0) or int(round(dur * fps)),
        "vcodec": v.get("codec_name"),
        "pix_fmt": v.get("pix_fmt"),
        "bitrate_kbps": round(int(d["format"].get("bit_rate") or 0) / 1000),
        "has_audio": a is not None,
        "acodec": a.get("codec_name") if a else None,
        "sample_rate": int(a.get("sample_rate") or 0) if a else None,
        "v_duration": float(v.get("duration") or dur),
        "a_duration": float(a.get("duration") or dur) if a else None,
    }


# ----------------------------------------------------------------- video passes
def scene_cuts(path, thr):
    r = run(["ffmpeg", "-hide_banner", "-nostats", *inp(path), "-an", "-vf",
             f"scale=320:-2,select='gt(scene,{thr})',metadata=print", "-f", "null", "-"])
    times, scores = [], []
    cur_t = None
    for line in r.stderr.splitlines():
        m = re.search(r"pts_time:([0-9.]+)", line)
        if m:
            cur_t = float(m.group(1))
        m = re.search(r"lavfi\.scene_score=([0-9.]+)", line)
        if m and cur_t is not None:
            times.append(round(cur_t, 3))
            scores.append(round(float(m.group(1)), 3))
            cur_t = None
    return [{"t": t, "score": s, "kind": "cut"} for t, s in zip(times, scores)]


def soft_transitions(path, hard_cuts, thr=0.45, fps=30):
    """叠化 / 经黑 / 快速转场：比较相隔 0.5s 的两帧的颜色直方图（scene score 只认硬切，会全部漏掉）。
    同一镜头里的运镜一般不会让整体配色突变，所以这个指标对「换了一个场景」敏感、对运镜不太敏感。
    仍可能把剧烈运镜/光效误判为转场 → 用 transitions_*.jpg 逐个确认。"""
    W, H = 64, 36
    p = subprocess.Popen(["ffmpeg", "-v", "error", *inp(path), "-an", "-vf", f"fps={fps},scale={W}:{H}",
                          "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    hs, lu = [], []
    n = W * H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        a = np.frombuffer(b, np.uint8).reshape(-1, 3)
        q = (a // 32).astype(np.int32)
        hs.append(np.bincount(q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2], minlength=512) / len(q))
        lu.append(a.mean() / 255)
    p.wait()
    if len(hs) < fps:
        return []
    hs, lu = np.array(hs), np.array(lu)
    k = int(0.5 * fps)
    dk = np.zeros(len(hs))
    dk[k:] = 0.5 * np.abs(hs[k:] - hs[:-k]).sum(1)
    d1 = np.zeros(len(hs))
    d1[1:] = 0.5 * np.abs(hs[1:] - hs[:-1]).sum(1)
    out = []
    for i in peaks(dk, int(1.0 * fps), thr):
        t = (i - k / 2) / fps
        if any(abs(t - c["t"]) < 0.6 for c in hard_cuts):
            continue
        lo = max(0, i - k)
        kind = "fade" if lu[lo:i + 1].min() < 0.06 else "fast" if d1[lo:i + 1].max() >= 0.35 else "dissolve"
        out.append({"t": round(t, 3), "score": round(float(dk[i]), 3), "kind": kind})
    return out


def transition_sheets(path, info, cuts, root, per_sheet=12, tile_w=300):
    """每个转场一行三格：前 0.5s / 转场中点 / 后 0.5s。"""
    if Image is None or not cuts:
        return []
    dur, fps = info["duration"], info["fps"]
    last = dur - 1.5 / fps
    times = []
    for c in cuts:
        for dt in (-0.5, 0.0, 0.5):
            times.append((min(max(0, c["t"] + dt), last), ""))
    tdir = os.path.join(root, "trans_frames")
    got = extract_frames(path, info, times, tdir, width=tile_w, prefix="trans_frames")
    by_n = {g["frame"]: g["img"] for g in got}
    f14 = font(15)
    out = []
    for si in range(0, len(cuts), per_sheet):
        group = cuts[si:si + per_sheet]
        cols = 2
        rows = math.ceil(len(group) / cols)
        th = int(tile_w * info["height"] / info["width"])
        lab = 22
        sheet = Image.new("RGB", (cols * (3 * tile_w + 12), rows * (th + lab)), (18, 18, 18))
        d = ImageDraw.Draw(sheet)
        for k, c in enumerate(group):
            x0 = (k % cols) * (3 * tile_w + 12)
            y0 = (k // cols) * (th + lab)
            for j, dt in enumerate((-0.5, 0.0, 0.5)):
                n = int(round(min(max(0, c["t"] + dt), last) * fps))
                img = by_n.get(n)
                if img:
                    sheet.paste(Image.open(os.path.join(root, img)).convert("RGB").resize((tile_w, th)),
                                (x0 + j * tile_w, y0 + lab))
            color = (255, 80, 80) if c.get("kind", "cut") == "cut" else (255, 170, 40)
            d.text((x0 + 4, y0 + 3), f"#{si + k + 1} {tc(c['t'])} {c.get('kind', 'cut')} {c['score']}  (-0.5s | 0 | +0.5s)",
                   fill=color, font=f14)
        name = f"sheets/transitions_{si // per_sheet + 1:02d}.jpg"
        os.makedirs(os.path.join(root, "sheets"), exist_ok=True)
        sheet.save(os.path.join(root, name), quality=85)
        out.append({"img": name, "from": group[0]["t"], "to": group[-1]["t"]})
    return out


def motion_pass(path, info, cap_fps=60):
    """Grey 96px-wide decode → per-frame mean abs diff (motion) and mean luma."""
    W = 96
    H = max(2, int(round(W * info["height"] / info["width"] / 2)) * 2)
    fps = info["fps"]
    vf = f"scale={W}:{H},format=gray"
    if fps > cap_fps:
        vf = f"fps={cap_fps}," + vf
        fps = cap_fps
    p = subprocess.Popen(["ffmpeg", "-v", "error", *inp(path), "-an", "-vf", vf, "-f", "rawvideo", "-"],
                         stdout=subprocess.PIPE)
    size = W * H
    prev = None
    motion, luma = [], []
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        f = np.frombuffer(buf, np.uint8).astype(np.float32)
        luma.append(float(f.mean() / 255))
        motion.append(0.0 if prev is None else float(np.abs(f - prev).mean() / 255))
        prev = f
    p.wait()
    return np.array(motion), np.array(luma), fps


def smooth(x, k):
    if k <= 1 or len(x) < k:
        return x
    w = np.ones(k) / k
    return np.convolve(x, w, mode="same")


def peaks(x, min_gap, thr):
    """Indices of local maxima above thr, at least min_gap apart (strongest first wins)."""
    cand = [i for i in range(1, len(x) - 1) if x[i] >= thr and x[i] >= x[i - 1] and x[i] >= x[i + 1]]
    cand.sort(key=lambda i: -x[i])
    keep = []
    for i in cand:
        if all(abs(i - j) >= min_gap for j in keep):
            keep.append(i)
    return sorted(keep)


def duplicate_stats(motion, fps):
    """Detect held/duplicate frames. eps chosen relative to the clip's motion level."""
    if len(motion) < 3:
        return {}
    moving = motion[motion > 0]
    base = np.median(moving) if len(moving) else 0
    eps = max(0.0008, base * 0.08)
    dup = motion < eps
    dup[0] = False
    # duplicates *inside motion* (neighbours moving) → 一拍N 或掉帧
    runs, i, n = [], 1, len(motion)
    while i < n:
        if dup[i]:
            j = i
            while j < n and dup[j]:
                j += 1
            before = motion[i - 1] if i - 1 >= 0 else 0
            after = motion[j] if j < n else 0
            if before > eps * 3 and after > eps * 3:
                runs.append((i, j - i))
            i = j
        else:
            i += 1
    unique_per_sec = []
    for s in range(int(math.ceil(len(motion) / fps))):
        seg = dup[int(s * fps):int((s + 1) * fps)]
        unique_per_sec.append(int(len(seg) - seg.sum()))
    lens = [r[1] for r in runs]
    pattern = None
    if lens:
        vals, cnts = np.unique(lens, return_counts=True)
        top = int(vals[np.argmax(cnts)])
        pattern = f"多数重复段长 {top} 帧 → 约一拍{top + 1}（有效动画帧率≈{fps / (top + 1):.1f}fps）"
    return {
        "eps": round(float(eps), 5),
        "dup_ratio": round(float(dup.mean()), 3),
        "runs_in_motion": len(runs),
        "pattern": pattern,
        "unique_frames_per_sec": unique_per_sec,
        "examples": [{"t": round(i / fps, 3), "frame": int(i), "len": int(l)} for i, l in runs[:30]],
    }


def flicker_events(luma, fps, thr=0.06):
    """Luma jump up-then-down (or down-then-up) within 3 frames."""
    ev = []
    d = np.diff(luma)
    for i in range(len(d) - 3):
        if abs(d[i]) > thr:
            back = d[i + 1:i + 4]
            if np.any(np.sign(back) == -np.sign(d[i])) and abs(back).max() > thr * 0.7:
                ev.append(round((i + 1) / fps, 3))
    out = []
    for t in ev:
        if not out or t - out[-1] > 0.2:
            out.append(t)
    return out


# ----------------------------------------------------------------- audio
def load_audio(path, sr):
    r = subprocess.run(["ffmpeg", "-v", "error", *inp(path), "-vn", "-ac", "1", "-ar", str(sr),
                        "-f", "s16le", "-"], capture_output=True)
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768.0


def audio_pass(y, sr):
    out = {"sr": sr}
    if len(y) < sr * 0.2:
        return out
    dur = len(y) / sr
    # waveform peaks for drawing (≈50 bins / s, capped)
    nb = int(min(4000, max(400, dur * 50)))
    edges = np.linspace(0, len(y), nb + 1).astype(int)
    out["peaks"] = [round(float(np.abs(y[edges[i]:edges[i + 1]]).max(initial=0)), 3) for i in range(nb)]
    # RMS @ 100Hz
    hop_r = sr // 100
    n_r = len(y) // hop_r
    rms = np.sqrt((y[:n_r * hop_r].reshape(n_r, hop_r) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    out["rms_db_mean"] = round(float(db.mean()), 1)
    # silence ≥ 0.3s below -45 dBFS
    sil, i = [], 0
    while i < n_r:
        if db[i] < -45:
            j = i
            while j < n_r and db[j] < -45:
                j += 1
            if (j - i) / 100 >= 0.3:
                sil.append([round(i / 100, 2), round(j / 100, 2)])
            i = j
        else:
            i += 1
    out["silences"] = sil
    # spectral-flux onset envelope (chunked to keep memory flat)
    n_fft, hop = 1024, 512
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(y) - n_fft) // hop if len(y) >= n_fft else 0
    flux = np.zeros(n_frames, np.float32)
    prev = None
    chunk = 2048
    for c0 in range(0, n_frames, chunk):
        idx = np.arange(c0, min(n_frames, c0 + chunk))
        frames = np.stack([y[i * hop:i * hop + n_fft] for i in idx]) * win
        S = np.log1p(10 * np.abs(np.fft.rfft(frames, axis=1)))
        if prev is not None:
            S_all = np.vstack([prev[None], S])
        else:
            S_all = np.vstack([S[:1], S])
        flux[idx] = np.maximum(0, np.diff(S_all, axis=0)).sum(1)
        prev = S[-1]
    env_fps = sr / hop
    if flux.max() > 0:
        flux = flux / flux.max()
    # adaptive threshold
    k = int(env_fps * 0.5) | 1
    pad = np.pad(flux, k // 2, mode="edge")
    med = np.array([np.median(pad[i:i + k]) for i in range(len(flux))])
    thr = med + 0.08
    onset_idx = [i for i in peaks(flux, int(env_fps * 0.08), 0.0) if flux[i] > thr[i]]
    onsets = [{"t": round(i / env_fps, 3), "s": round(float(flux[i]), 3)} for i in onset_idx]
    out["onsets"] = onsets
    # tempo via autocorrelation of onset envelope
    e = flux - flux.mean()
    if len(e) > env_fps * 4:
        ac = np.correlate(e, e, mode="full")[len(e) - 1:]
        ac = ac / (ac[0] + 1e-9)
        lo, hi = int(env_fps * 60 / 200), int(env_fps * 60 / 60)
        lags = np.arange(lo, min(hi, len(ac) - 1))
        if len(lags):
            bpm_l = 60 * env_fps / lags
            weight = np.exp(-0.5 * (np.log2(bpm_l / 120) / 1.0) ** 2)
            best = lags[np.argmax(ac[lags] * weight)]
            bpm = 60 * env_fps / best
            conf = float(ac[best])
            # phase: offset maximising envelope on the grid
            P = best
            scores = [flux[o::P].sum() for o in range(P)]
            off = int(np.argmax(scores))
            beats = [round(i / env_fps, 3) for i in range(off, len(flux), P)]
            out["tempo"] = {"bpm": round(float(bpm), 1), "confidence": round(conf, 2),
                            "beat_period_s": round(P / env_fps, 3), "beats": beats,
                            "note": "自相关估计；confidence<0.2 时说明节奏不规则或没有稳定节拍，别硬套 BPM"}
    out["onset_env_fps"] = round(env_fps, 2)
    return out


def sync_pass(onsets, visual_events, fps, window=0.5):
    """Strong onsets ↔ nearest visual event (cut / motion peak). Offset in frames (+ = 画面晚于声音)."""
    if not onsets or not visual_events:
        return {}
    strengths = np.array([o["s"] for o in onsets])
    cut = np.percentile(strengths, 70)
    strong = [o for o in onsets if o["s"] >= cut]
    ve = np.array(sorted(visual_events))
    pairs = []
    for o in strong:
        j = np.argmin(np.abs(ve - o["t"]))
        dt = ve[j] - o["t"]
        if abs(dt) <= window:
            pairs.append({"audio_t": o["t"], "visual_t": round(float(ve[j]), 3), "offset_frames": round(dt * fps, 1)})
    if not pairs:
        return {"strong_onsets": len(strong), "matched": 0}
    offs = np.array([p["offset_frames"] for p in pairs])
    return {
        "strong_onsets": len(strong),
        "matched": len(pairs),
        "median_offset_frames": round(float(np.median(offs)), 1),
        "within_2_frames": round(float((np.abs(offs) <= 2).mean()), 2),
        "pairs": pairs[:80],
        "note": "正数=画面事件晚于声音。|中位数|≤2 帧说明作者刻意卡点；整体偏移>3帧多半是导出/剪辑的音画不同步",
    }


# ----------------------------------------------------------------- frames + sheets
def pick_frame_times(info, cuts, mpeaks_t, max_frames):
    """Even coverage first, then cut frames, then motion peaks, then pre-cut frames.
    Every category is subsampled evenly over time so long videos stay covered end to end."""
    dur = info["duration"]
    fps = info["fps"]
    last = max(0, dur - 1.5 / fps)

    def clamp(t):
        return round(min(max(0, t), last), 3)

    def even(lst, k):
        if k <= 0 or not lst:
            return []
        if len(lst) <= k:
            return lst
        idx = np.linspace(0, len(lst) - 1, k).round().astype(int)
        return [lst[i] for i in sorted(set(idx))]

    n_uni = max(8, max_frames // 3)
    uniform = [(clamp(dur * (k + 0.5) / n_uni), "") for k in range(n_uni)]
    room = max_frames - n_uni
    cut_f = even([(clamp(c["t"] + 1.0 / fps), "CUT") for c in cuts], room)
    room -= len(cut_f)
    peak_f = even([(clamp(t), "PEAK") for t in mpeaks_t], room)
    room -= len(peak_f)
    pre_f = even([(clamp(c["t"] - 1.0 / fps), "PRE") for c in cuts], room)
    merged = sorted(uniform + cut_f + peak_f + pre_f)
    out = []
    for t, tag in merged:
        if out and t - out[-1][0] < 0.12:
            if tag:
                out[-1][1].add(tag)
            continue
        out.append([t, {tag} if tag else set()])
    return [(t, "+".join(sorted(tg))) for t, tg in out]


def extract_frames(path, info, times, out_dir, width=480, prefix="frames"):
    os.makedirs(out_dir, exist_ok=True)
    fps = info["fps"]
    nums = sorted({int(round(t * fps)) for t, _ in times})
    expr = "+".join(f"eq(n\\,{n})" for n in nums)
    tmp = os.path.join(out_dir, "_tmp_%05d.jpg")
    vf = f"select='{expr}',scale={width}:-2"
    # long select expressions → write filter script
    script = os.path.join(out_dir, "_select.txt")
    with open(script, "w") as f:
        f.write(vf)
    r = run(["ffmpeg", "-v", "error", "-y", *inp(path), "-an", "-filter_script:v", script,
             "-fps_mode", "passthrough", "-q:v", "3", tmp])
    if r.returncode != 0:  # older ffmpeg
        run(["ffmpeg", "-v", "error", "-y", *inp(path), "-an", "-filter_script:v", script,
             "-vsync", "0", "-q:v", "3", tmp])
    os.remove(script)
    got = sorted(f for f in os.listdir(out_dir) if f.startswith("_tmp_"))
    frames = []
    tag_by_n = {}
    for t, tag in times:
        tag_by_n[int(round(t * fps))] = tag
    for fn, n in zip(got, nums):
        t = n / fps
        name = f"t{t:08.3f}_F{n:05d}.jpg"
        os.replace(os.path.join(out_dir, fn), os.path.join(out_dir, name))
        frames.append({"t": round(t, 3), "frame": n, "tag": tag_by_n.get(n, ""), "img": f"{prefix}/{name}"})
    for fn in got[len(nums):]:
        os.remove(os.path.join(out_dir, fn))
    return frames


def contact_sheets(frames, root, per_sheet=20, cols=4, tile_w=360):
    if Image is None or not frames:
        return []
    os.makedirs(os.path.join(root, "sheets"), exist_ok=True)
    f14 = font(16)
    sheets = []
    for si in range(0, len(frames), per_sheet):
        group = frames[si:si + per_sheet]
        ims = [Image.open(os.path.join(root, fr_["img"])).convert("RGB") for fr_ in group]
        th = int(ims[0].height * tile_w / ims[0].width)
        rows = math.ceil(len(ims) / cols)
        lab = 24
        sheet = Image.new("RGB", (cols * tile_w, rows * (th + lab)), (18, 18, 18))
        d = ImageDraw.Draw(sheet)
        for k, (im, fr_) in enumerate(zip(ims, group)):
            x, y = (k % cols) * tile_w, (k // cols) * (th + lab)
            sheet.paste(im.resize((tile_w, th)), (x, y + lab))
            color = (255, 80, 80) if "CUT" in fr_["tag"] else (255, 200, 60) if "PEAK" in fr_["tag"] else (230, 230, 230)
            d.text((x + 6, y + 3), f"{tc(fr_['t'])}  F{fr_['frame']:05d} {fr_['tag']}", fill=color, font=f14)
        name = f"sheets/sheet_{si // per_sheet + 1:02d}_{tc(group[0]['t']).replace(':', 'm')}-{tc(group[-1]['t']).replace(':', 'm')}.jpg"
        sheet.save(os.path.join(root, name), quality=85)
        sheets.append({"img": name, "from": group[0]["t"], "to": group[-1]["t"]})
    return sheets


def timeline_png(root, info, motion, mfps, audio, cuts, mpeaks_t):
    if Image is None:
        return None
    W, H = 1600, 420
    im = Image.new("RGB", (W, H), (250, 247, 240))
    d = ImageDraw.Draw(im)
    f = font(13)
    dur = max(info["duration"], 1e-3)
    L, R = 40, W - 10

    def X(t):
        return L + (R - L) * t / dur

    # audio band
    d.text((4, 10), "AUDIO", fill=(120, 0, 0), font=f)
    pk = audio.get("peaks") or []
    mid, amp = 95, 70
    for i, p in enumerate(pk):
        x = L + (R - L) * i / max(1, len(pk))
        d.line([(x, mid - p * amp), (x, mid + p * amp)], fill=(190, 60, 50))
    for o in audio.get("onsets", []):
        if o["s"] > 0.35:
            d.line([(X(o["t"]), 170), (X(o["t"]), 180)], fill=(40, 40, 40))
    tp = audio.get("tempo") or {}
    if tp.get("confidence", 0) >= 0.2:
        for b in tp.get("beats", []):
            d.line([(X(b), 182), (X(b), 188)], fill=(30, 90, 200))
    # motion band
    d.text((4, 205), "MOTION", fill=(0, 60, 120), font=f)
    if len(motion):
        m = smooth(motion, 3)
        mx = np.percentile(m, 99.5) or 1
        pts = [(X(i / mfps), 380 - min(1, m[i] / mx) * 170) for i in range(len(m))]
        d.line(pts, fill=(30, 90, 200), width=1)
    for t in mpeaks_t:
        d.ellipse([X(t) - 3, 205, X(t) + 3, 211], fill=(240, 170, 20))
    # cuts
    for c in cuts:
        col = (230, 30, 30) if c.get("kind", "cut") == "cut" else (245, 150, 20)
        d.line([(X(c["t"]), 0), (X(c["t"]), H - 22)], fill=col, width=2)
    # ticks
    step = 1 if dur <= 20 else 2 if dur <= 60 else 5 if dur <= 180 else 15 if dur <= 900 else 60
    t = 0
    while t <= dur:
        d.line([(X(t), H - 22), (X(t), H - 16)], fill=(0, 0, 0))
        d.text((X(t) + 2, H - 16), f"{t:g}s", fill=(0, 0, 0), font=f)
        t += step
    path = os.path.join(root, "timeline.png")
    im.save(path)
    return "timeline.png"


# ----------------------------------------------------------------- transcript
def transcribe(path, model_size):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return {"error": "faster-whisper 未安装：pip install faster-whisper 后重跑 --transcribe"}
    y = load_audio(path, 16000)
    m = WhisperModel(model_size, device="cpu", compute_type="int8")
    segs, info = m.transcribe(y, vad_filter=True)
    return {"language": info.language,
            "segments": [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segs]}


# ----------------------------------------------------------------- report
def write_md(root, A):
    i = A["info"]
    L = []
    L.append(f"# 视频分析: {os.path.basename(i['file'])}\n")
    L.append(f"- 时长 {i['duration']}s · {i['fps']}fps · {i['width']}x{i['height']} · {i['vcodec']} · {i['bitrate_kbps']}kbps · 音轨: {'有' if i['has_audio'] else '无'}")
    cuts = A["cuts"]
    shots = A["shots"]
    kinds = {}
    for c in cuts:
        kinds[c.get("kind", "cut")] = kinds.get(c.get("kind", "cut"), 0) + 1
    kz = {"cut": "硬切", "dissolve": "叠化/变形/运镜换景", "fade": "经黑", "fast": "快速转场"}
    L.append("- 转场构成: " + ("，".join(f"{kz.get(k, k)} {v}" for k, v in kinds.items()) or "无") +
             "（非硬切的是直方图检测的候选，需在 transitions_*.jpg 里逐个确认）")
    L.append(f"- 切点 {len(cuts)} 个 → {len(shots)} 个镜头；平均镜头时长 ASL {A['asl']}s（最短 {min(s['len'] for s in shots):.2f}s / 最长 {max(s['len'] for s in shots):.2f}s）")
    ds = A.get("duplicates") or {}
    if ds:
        L.append(f"- 重复帧比例 {ds.get('dup_ratio')}；运动中重复段 {ds.get('runs_in_motion')} 处。{ds.get('pattern') or ''}")
    if A.get("flicker"):
        L.append(f"- 亮度闪跳 {len(A['flicker'])} 处: {A['flicker'][:12]}")
    au = A.get("audio") or {}
    if au.get("tempo"):
        tp = au["tempo"]
        if tp["confidence"] >= 0.2:
            L.append(f"- 节奏估计 {tp['bpm']} BPM（置信 {tp['confidence']}，拍长 {tp['beat_period_s']}s）")
        else:
            L.append(f"- 没有稳定节拍（BPM 自相关置信 {tp['confidence']} < 0.2；口播/自由节奏常见），按起音点而不是拍网格分析")
    if au.get("onsets") is not None:
        sil = au.get("silences") or []
        L.append(f"- 起音点 {len(au['onsets'])} 个；静音段 {len(sil)} 个" + (f"，前几个: {sil[:8]}" if sil else ""))
    sy = A.get("sync") or {}
    if sy.get("matched"):
        L.append(f"- 声画对齐: 强起音 {sy['strong_onsets']} 个，匹配到画面事件 {sy['matched']} 个，偏移中位数 {sy['median_offset_frames']} 帧，±2 帧内占 {int(sy['within_2_frames'] * 100)}%（{sy['note']}）")
    L.append("\n## 镜头表（切点来自 scene score，单镜头长片会很少，这时看运动峰值）\n")
    L.append("| # | 起 | 止 | 时长 | 入点转场 | 分数 |")
    L.append("|---|---|---|---|---|---|")
    for k, s in enumerate(shots, 1):
        L.append(f"| {k} | {tc(s['start'])} | {tc(s['end'])} | {s['len']:.2f}s | {kz.get(s.get('kind'), '')} | {s.get('score', '')} |")
    L.append("\n## 运动峰值（速度最快/撞击/甩镜的位置）\n")
    L.append(", ".join(f"{tc(t)}" for t in A["motion_peaks"][:60]) or "无")
    L.append("\n## 先看这些图\n")
    L.append(f"1. `timeline.png` —— 一眼看结构：红线=硬切 橙线=叠化/经黑等软转场，上=音频波形+起音点(黑)+拍点(蓝)，下=运动能量+峰值(黄)")
    for s in A["sheets"]:
        L.append(f"2. `{s['img']}`  ({tc(s['from'])}–{tc(s['to'])})")
    for s in A.get("transition_sheets", []):
        L.append(f"2. `{s['img']}`  转场前/中/后对照 ({tc(s['from'])}–{tc(s['to'])})")
    L.append("3. 某段要逐帧看：`python3 scripts/dense_frames.py VIDEO START END --fps 24`")
    if A.get("transcript"):
        tr = A["transcript"]
        L.append("\n## 口播/台词\n")
        if tr.get("error"):
            L.append(tr["error"])
        for s in tr.get("segments", []):
            L.append(f"- [{tc(s['start'])}] {s['text']}")
        if not tr.get("error") and not tr.get("segments"):
            L.append("未检测到口播（纯音乐/音效片）")
    with open(os.path.join(root, "analysis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--scene", type=float, default=0.3, help="切点阈值，动画/一镜到底可调低到 0.2")
    ap.add_argument("--soft", type=float, default=0.45, help="叠化/经黑转场阈值(直方图距离)，0=关闭；误报多就调高到 0.6")
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--transcribe", action="store_true")
    ap.add_argument("--whisper-model", default="small")
    a = ap.parse_args()

    root = a.out or ("analysis" if is_url(a.video) else os.path.splitext(a.video)[0] + "_analysis")
    os.makedirs(root, exist_ok=True)
    info = probe(a.video)
    print(f"[1/6] probe: {info['duration']}s {info['fps']}fps {info['width']}x{info['height']}", file=sys.stderr)

    hard = scene_cuts(a.video, a.scene)
    soft = soft_transitions(a.video, hard, a.soft) if a.soft > 0 else []
    cuts = sorted(hard + soft, key=lambda c: c["t"])
    print(f"[2/6] cuts: {len(hard)} hard + {len(soft)} soft", file=sys.stderr)

    motion, luma, mfps = motion_pass(a.video, info)
    ms = smooth(motion, max(1, int(mfps / 15)))
    # exclude cut frames from motion peaks (a cut is not motion)
    cut_frames = {int(round(c["t"] * mfps)) for c in hard}
    ms_nc = ms.copy()
    for cf in cut_frames:
        ms_nc[max(0, cf - 2):cf + 3] = 0
    thr = np.percentile(ms_nc, 90) if len(ms_nc) else 0
    mp_idx = peaks(ms_nc, int(mfps * 0.4), thr)
    motion_peaks = [round(i / mfps, 3) for i in mp_idx]
    dups = duplicate_stats(motion, mfps)
    flick = [t for t in flicker_events(luma, mfps)
             if all(abs(t - c["t"]) > 2.5 / mfps for c in cuts)]
    print(f"[3/6] motion: {len(motion)} frames, {len(motion_peaks)} peaks", file=sys.stderr)

    audio = {}
    if info["has_audio"]:
        y = load_audio(a.video, 22050)
        audio = audio_pass(y, 22050)
    print(f"[4/6] audio: {len(audio.get('onsets', []))} onsets, tempo={audio.get('tempo', {}).get('bpm')}", file=sys.stderr)

    visual_events = [c["t"] for c in cuts] + motion_peaks
    sync = sync_pass(audio.get("onsets", []), visual_events, info["fps"]) if audio else {}

    bounds = [0.0] + [c["t"] for c in cuts] + [info["duration"]]
    shots = []
    for k in range(len(bounds) - 1):
        s = {"start": round(bounds[k], 3), "end": round(bounds[k + 1], 3), "len": round(bounds[k + 1] - bounds[k], 3)}
        if k > 0:
            s["score"] = cuts[k - 1]["score"]
            s["kind"] = cuts[k - 1].get("kind", "cut")
        shots.append(s)
    asl = round(float(np.mean([s["len"] for s in shots])), 2)

    times = pick_frame_times(info, cuts, motion_peaks, a.max_frames)
    frames = extract_frames(a.video, info, times, os.path.join(root, "frames"))
    sheets = contact_sheets(frames, root)
    tsheets = transition_sheets(a.video, info, cuts, root)
    tl = timeline_png(root, info, motion, mfps, audio, cuts, motion_peaks)
    print(f"[5/6] frames: {len(frames)}, sheets: {len(sheets)}", file=sys.stderr)

    transcript = transcribe(a.video, a.whisper_model) if a.transcribe and info["has_audio"] else None

    # downsample curves for the page (≤ 3000 points)
    step = max(1, len(motion) // 3000)
    A = {
        "info": info,
        "cuts": cuts,
        "shots": shots,
        "asl": asl,
        "motion": {"fps": mfps / step, "values": [round(float(v), 4) for v in motion[::step]]},
        "luma": [round(float(v), 3) for v in luma[::step]],
        "motion_peaks": motion_peaks,
        "duplicates": dups,
        "flicker": flick,
        "audio": audio,
        "sync": sync,
        "frames": frames,
        "sheets": sheets,
        "transition_sheets": tsheets,
        "timeline": tl,
        "transcript": transcript,
    }
    with open(os.path.join(root, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(A, f, ensure_ascii=False)
    write_md(root, A)
    print(f"[6/6] done → {os.path.abspath(root)}/analysis.md", file=sys.stderr)
    print(os.path.abspath(root))


if __name__ == "__main__":
    main()
