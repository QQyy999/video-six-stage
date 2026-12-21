#!/usr/bin/env python3
"""阶段四「自主审查」里能用机器量的部分：渲染/导出后的硬伤体检。

Usage:
  python3 qa_check.py RENDER.mp4 [-o OUT_DIR] [--expect-size 1080x1920] [--expect-fps 30]
                      [--expect-duration 30] [--lufs -14]

检查项（PASS / WARN / FAIL）:
  参数     分辨率、帧率、时长、像素格式(yuv420p 兼容性)、码率
  掉帧     视频时间戳间隔 > 1.5 帧
  卡顿     运动中出现重复帧（非一拍二风格时多半是渲染/导出问题）
  音画     音轨与视频轨时长差、强起音点与画面事件的整体偏移
  黑帧     blackdetect
  冻结     freezedetect（可能是刻意停顿，标 WARN 让人判断）
  闪烁     亮度一帧内跳变又回落
  静音     silencedetect
  响度     EBU R128 integrated / true peak / 削波
不覆盖（要看帧判断）：穿模、文字可读性、构图、审美 → 用 analyze_video.py 的接触表 + dense_frames.py。
"""
import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_video as av  # noqa: E402


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def ts_gaps(path, fps):
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
             "-of", "csv=p=0", *av.ua(path), path])
    pts = sorted(float(x) for x in r.stdout.split() if x and x != "N/A")
    if len(pts) < 3:
        return []
    d = np.diff(pts)
    nominal = 1.0 / fps
    bad = np.where(d > 1.5 * nominal)[0]
    return [{"t": round(pts[i], 3), "gap_frames": round(float(d[i] / nominal), 1)} for i in bad]


def detect(path, vf=None, af=None, pat=None):
    cmd = ["ffmpeg", "-hide_banner", "-nostats", *av.inp(path)]
    if vf:
        cmd += ["-an", "-vf", vf]
    if af:
        cmd += ["-vn", "-af", af]
    cmd += ["-f", "null", "-"]
    return run(cmd).stderr


def loudness(path):
    err = detect(path, af="ebur128=peak=true")
    summary = err[err.rfind("Summary:"):] if "Summary:" in err else ""
    I = re.search(r"I:\s+(-?[0-9.]+) LUFS", summary)
    tp = re.search(r"Peak:\s+(-?[0-9.]+) dBFS", summary)
    lra = re.search(r"LRA:\s+(-?[0-9.]+) LU", summary)
    return {"I": float(I.group(1)) if I else None, "true_peak": float(tp.group(1)) if tp else None,
            "LRA": float(lra.group(1)) if lra else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--expect-size", default=None, help="如 1080x1920")
    ap.add_argument("--expect-fps", type=float, default=None)
    ap.add_argument("--expect-duration", type=float, default=None)
    ap.add_argument("--lufs", type=float, default=-14.0, help="目标响度（短视频平台常用 -14，【参考值】）")
    ap.add_argument("--allow-holds", action="store_true", help="一拍二/定格是风格，不算卡顿")
    a = ap.parse_args()

    out = a.out or ("qa" if av.is_url(a.video) else os.path.splitext(a.video)[0] + "_qa")
    os.makedirs(out, exist_ok=True)
    info = av.probe(a.video)
    fps = info["fps"]
    R = []

    def add(name, level, detail):
        R.append({"check": name, "level": level, "detail": detail})

    # --- params
    size = f"{info['width']}x{info['height']}"
    if a.expect_size and a.expect_size != size:
        add("分辨率", "FAIL", f"{size}，期望 {a.expect_size}")
    else:
        add("分辨率", "PASS", size)
    if a.expect_fps and abs(fps - a.expect_fps) > 0.05:
        add("帧率", "FAIL", f"{fps}，期望 {a.expect_fps}")
    else:
        add("帧率", "PASS", f"{fps}")
    if a.expect_duration and abs(info["duration"] - a.expect_duration) > 0.5:
        add("时长", "WARN", f"{info['duration']}s，期望 {a.expect_duration}s")
    else:
        add("时长", "PASS", f"{info['duration']}s")
    add("像素格式", "PASS" if info["pix_fmt"] in ("yuv420p", "yuvj420p") else "WARN",
        f"{info['pix_fmt']}（非 yuv420p 在部分手机/平台上会花屏或被二次转码）")

    # --- dropped frames by timestamp
    gaps = ts_gaps(a.video, fps)
    add("掉帧(时间戳)", "FAIL" if gaps else "PASS", f"{len(gaps)} 处" + (f": {gaps[:10]}" if gaps else ""))

    # --- motion / stutter / flicker
    motion, luma, mfps = av.motion_pass(a.video, info)
    dups = av.duplicate_stats(motion, mfps)
    n_runs = dups.get("runs_in_motion", 0)
    if n_runs and not a.allow_holds:
        add("卡顿(运动中重复帧)", "WARN", f"{n_runs} 处，{dups.get('pattern')}；例: {dups.get('examples', [])[:8]}。"
            "若作品本身是一拍二/定格风格，加 --allow-holds")
    else:
        add("卡顿(运动中重复帧)", "PASS", f"{n_runs} 处")
    cuts = av.scene_cuts(a.video, 0.3)
    flick = [t for t in av.flicker_events(luma, mfps) if all(abs(t - c["t"]) > 2.5 / mfps for c in cuts)]
    add("闪烁", "WARN" if flick else "PASS", f"{len(flick)} 处" + (f": {flick[:12]}" if flick else ""))

    # --- black / freeze
    err = detect(a.video, vf="blackdetect=d=0.1:pix_th=0.10")
    blacks = [(float(s), float(e)) for s, e in re.findall(r"black_start:([0-9.]+) black_end:([0-9.]+)", err)]
    add("黑帧", "WARN" if blacks else "PASS", f"{blacks[:10]}" if blacks else "无")
    err = detect(a.video, vf="freezedetect=n=-60dB:d=0.5")
    fz = re.findall(r"freeze_start: ([0-9.]+)", err)
    add("冻结画面≥0.5s", "WARN" if fz else "PASS", (f"起点 {fz[:10]}（确认是不是刻意停顿）" if fz else "无"))

    # --- audio
    if info["has_audio"]:
        drift = abs((info["a_duration"] or 0) - info["v_duration"])
        lvl = "PASS" if drift <= 1 / fps else "WARN" if drift <= 0.1 else "FAIL"
        add("音视频轨时长差", lvl, f"{drift * 1000:.0f}ms")
        y = av.load_audio(a.video, 22050)
        au = av.audio_pass(y, 22050)
        mp = [round(i / mfps, 3) for i in av.peaks(av.smooth(motion, 3), int(mfps * 0.4), np.percentile(motion, 90))]
        sync = av.sync_pass(au.get("onsets", []), [c["t"] for c in cuts] + mp, fps)
        if sync.get("matched", 0) >= 5:
            off = sync["median_offset_frames"]
            add("声画整体偏移", "PASS" if abs(off) <= 2 else "WARN",
                f"强起音↔画面事件偏移中位数 {off} 帧（{sync['matched']} 对；正=画面晚）")
        else:
            add("声画整体偏移", "PASS", "可配对事件太少，人工听看")
        clip = int((np.abs(y) >= 0.999).sum())
        add("削波", "FAIL" if clip > 50 else "WARN" if clip else "PASS", f"{clip} 个满幅采样")
        err = detect(a.video, af="silencedetect=n=-50dB:d=0.5")
        sil = re.findall(r"silence_start: ([0-9.]+)", err)
        add("静音≥0.5s", "WARN" if sil else "PASS", f"起点 {sil[:10]}" if sil else "无")
        L = loudness(a.video)
        if L["I"] is not None:
            lvl = "PASS" if abs(L["I"] - a.lufs) <= 2 else "WARN"
            add("响度", lvl, f"I={L['I']} LUFS（目标 {a.lufs}±2），LRA={L['LRA']}")
        if L["true_peak"] is not None:
            add("真峰值", "PASS" if L["true_peak"] <= -1.0 else "WARN", f"{L['true_peak']} dBTP（建议 ≤ -1）")
    else:
        add("音轨", "WARN", "没有音轨")

    rank = {"FAIL": 2, "WARN": 1, "PASS": 0}
    worst = max((rank[r["level"]] for r in R), default=0)
    verdict = ["PASS", "WARN", "FAIL"][worst]
    res = {"video": os.path.abspath(a.video), "verdict": verdict, "info": info, "checks": R}
    with open(os.path.join(out, "qa.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    md = [f"# QA: {os.path.basename(a.video)} → **{verdict}**\n", "| 检查 | 结果 | 说明 |", "|---|---|---|"]
    for r in sorted(R, key=lambda r: -rank[r["level"]]):
        md.append(f"| {r['check']} | {r['level']} | {r['detail']} |")
    md.append("\n机器查不了的（要看帧）：穿模、文字可读性/安全区、构图、材质、动作是否自然 → 看 analyze_video.py 接触表 + dense_frames.py")
    with open(os.path.join(out, "qa.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(os.path.abspath(out), file=sys.stderr)


if __name__ == "__main__":
    main()
