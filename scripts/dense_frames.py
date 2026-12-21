#!/usr/bin/env python3
"""逐帧/慢放看一段：把 [START, END] 按指定帧率抽出来拼成带帧号的接触表。

Usage:
  python3 dense_frames.py VIDEO START END [--fps 24] [--cols 6] [--width 300] [-o out.jpg | -o DIR]
  START/END 可写秒(12.4) 或 mm:ss.xxx (00:12.400)

用途：看运动曲线/缓动、转场的具体帧、口型/动作是否卡在声音上、穿模、闪烁。
fps 用原片帧率就是真正逐帧；24 适合看缓动；8~12 适合看一个动作的姿势序列。
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_video import inp, is_url, ua  # noqa: E402


def parse_t(s):
    if ":" in s:
        m, sec = s.split(":", 1)
        return int(m) * 60 + float(sec)
    return float(s)


def font(size):
    for p in ["/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
              "C:/Windows/Fonts/consola.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def src_fps(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=avg_frame_rate", "-of", "default=nw=1:nk=1", *ua(path), path], capture_output=True, text=True)
    n, d = (r.stdout.strip() or "30/1").split("/")
    return float(n) / float(d) if float(d) else 30.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("start")
    ap.add_argument("end")
    ap.add_argument("--fps", type=float, default=24)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--width", type=int, default=300)
    ap.add_argument("--max", type=int, default=72, help="最多帧数，超过自动降帧率")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()

    t0, t1 = parse_t(a.start), parse_t(a.end)
    if t1 <= t0:
        sys.exit("END 必须大于 START")
    fps = a.fps
    if (t1 - t0) * fps > a.max:
        fps = a.max / (t1 - t0)
        print(f"帧数超过 {a.max}，降到 {fps:.2f}fps；要更密就缩短区间", file=sys.stderr)
    sfps = src_fps(a.video)
    tmp = tempfile.mkdtemp()
    subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0}", *inp(a.video), "-t", f"{t1 - t0}", "-an",
                    "-vf", f"fps={fps},scale={a.width}:-2", os.path.join(tmp, "f_%04d.jpg")], check=True)
    files = sorted(os.listdir(tmp))
    if not files:
        sys.exit("这个区间没抽到帧")
    ims = [Image.open(os.path.join(tmp, f)).convert("RGB") for f in files]
    w, h = ims[0].size
    lab = 20
    rows = math.ceil(len(ims) / a.cols)
    sheet = Image.new("RGB", (a.cols * w, rows * (h + lab)), (15, 15, 15))
    d = ImageDraw.Draw(sheet)
    f = font(14)
    for k, im in enumerate(ims):
        t = t0 + k / fps
        x, y = (k % a.cols) * w, (k // a.cols) * (h + lab)
        sheet.paste(im, (x, y + lab))
        d.text((x + 4, y + 2), f"#{k + 1} {t:7.3f}s F{int(round(t * sfps)):05d}", fill=(240, 240, 240), font=f)
    base = "dense" if is_url(a.video) else os.path.splitext(a.video)[0] + "_dense"
    name = f"{os.path.basename(base)}_{t0:.2f}-{t1:.2f}.jpg"
    if a.out and not a.out.lower().endswith((".jpg", ".jpeg", ".png")):  # -o 给的是目录
        os.makedirs(a.out, exist_ok=True)
        out = os.path.join(a.out, name)
    else:
        out = a.out or f"{base}_{t0:.2f}-{t1:.2f}.jpg"
    sheet.save(out, quality=88)
    shutil.rmtree(tmp)
    print(os.path.abspath(out))


if __name__ == "__main__":
    main()
