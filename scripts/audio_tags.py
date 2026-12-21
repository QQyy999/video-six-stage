#!/usr/bin/env python3
"""「听」声音：逐窗口识别这一段是什么声音（人声 / 音乐 / 乐器 / 各类音效 / 静音）。

Usage:
  python3 audio_tags.py VIDEO [-o OUT_DIR] [--win 2.0] [--hop 1.0] [--labels extra1,extra2]

用 CLAP（laion/clap-htsat-unfused，零样本音频-文本匹配）给每个时间窗口打标签。
依赖较重：pip install torch transformers（CPU 即可，首次运行会下载约 600MB 模型）。
输出到 OUT_DIR（默认和 analyze_video.py 同目录）：
  audio_tags.json  每个窗口的前 3 个标签和分数
  audio_tags.md    分段摘要：哪里是人声、哪里是纯音乐、哪些时间点出现了音效（whoosh/撞击/点击…）
说明：零样本模型的结果是「模型估计」，适合回答“这里有没有配音效、是人声还是音乐、用的什么乐器”，
细到具体音色、混音好坏仍要结合波形和起音点数据判断，写报告时标【模型估计】。
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_video import inp, is_url  # noqa: E402

LABELS = {
    "speech": "人声说话",
    "singing voice": "人声演唱",
    "electronic music": "电子音乐",
    "orchestral music with strings": "管弦/弦乐",
    "piano music": "钢琴",
    "drum beat": "鼓点",
    "deep bass": "低音",
    "ambient pad music": "氛围铺底",
    "whoosh swoosh transition sound effect": "嗖声转场音效",
    "impact hit boom sound effect": "撞击/重音音效",
    "click or button press sound": "点击/按键声",
    "riser tension build-up sound effect": "上升铺垫音效",
    "glitch digital sound effect": "数字故障音效",
    "camera shutter sound": "快门声",
    "water drops": "水滴声",
    "car engine roaring": "引擎声",
    "mechanical whirring": "机械运转声",
    "nature ambience birds wind": "自然环境声",
    "crowd cheering applause": "人群欢呼",
    "silence": "静音",
}
SFX = {"嗖声转场音效", "撞击/重音音效", "点击/按键声", "上升铺垫音效", "数字故障音效", "快门声", "水滴声",
       "引擎声", "机械运转声"}
VOICE = {"人声说话", "人声演唱"}


def load_audio(path, sr=48000):
    r = subprocess.run(["ffmpeg", "-v", "error", *inp(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
                       capture_output=True)
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768.0


def tc(t):
    m, s = divmod(max(t, 0), 60)
    return f"{int(m):02d}:{s:04.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--win", type=float, default=2.0)
    ap.add_argument("--hop", type=float, default=1.0)
    ap.add_argument("--labels", default="", help="追加英文标签，逗号分隔（如 'cat meowing,typing on keyboard'）")
    ap.add_argument("--model", default="laion/clap-htsat-unfused")
    a = ap.parse_args()
    try:
        import torch
        from transformers import ClapModel, ClapProcessor
    except ImportError:
        sys.exit("需要: pip install torch transformers（CPU 版 torch: --index-url https://download.pytorch.org/whl/cpu）")

    labels = dict(LABELS)
    for x in [s.strip() for s in a.labels.split(",") if s.strip()]:
        labels[x] = x
    en = list(labels)
    out = a.out or ("analysis" if is_url(a.video) else os.path.splitext(a.video)[0] + "_analysis")
    os.makedirs(out, exist_ok=True)

    sr = 48000
    y = load_audio(a.video, sr)
    if len(y) < sr:
        sys.exit("音频太短或没有音轨")
    dur = len(y) / sr
    def emb(o):  # transformers 4 返回张量，5 返回 BaseModelOutputWithPooling（pooler_output 即投影后的 512 维）
        return o if torch.is_tensor(o) else o.pooler_output

    model = ClapModel.from_pretrained(a.model).eval()
    proc = ClapProcessor.from_pretrained(a.model)
    with torch.no_grad():
        ti = proc(text=[f"the sound of {l}" for l in en], return_tensors="pt", padding=True)
        te = emb(model.get_text_features(**ti))
        te = te / te.norm(dim=-1, keepdim=True)
        starts = np.arange(0, max(dur - a.win, 0) + 1e-6, a.hop)
        rows = []
        B = 16
        for i in range(0, len(starts), B):
            chunk = [y[int(s * sr):int((s + a.win) * sr)] for s in starts[i:i + B]]
            try:
                ai = proc(audio=chunk, sampling_rate=sr, return_tensors="pt")
            except TypeError:
                ai = proc(audios=chunk, sampling_rate=sr, return_tensors="pt")
            ae = emb(model.get_audio_features(**ai))
            ae = ae / ae.norm(dim=-1, keepdim=True)
            logits = (ae @ te.T) * model.logit_scale_a.exp()
            probs = logits.softmax(-1).numpy()
            for s, p in zip(starts[i:i + B], probs):
                rms = float(np.sqrt((y[int(s * sr):int((s + a.win) * sr)] ** 2).mean() + 1e-12))
                top = np.argsort(-p)[:3]
                rows.append({"t": round(float(s), 2), "rms_db": round(20 * np.log10(rms + 1e-9), 1),
                             "top": [[labels[en[k]], round(float(p[k]), 3)] for k in top]})
            print(f"\r{min(i + B, len(starts))}/{len(starts)}", end="", file=sys.stderr)
    print(file=sys.stderr)

    # summaries
    first = [r["top"][0][0] for r in rows]
    cnt = {}
    for f in first:
        cnt[f] = cnt.get(f, 0) + 1
    voice_win = [r for r in rows if any(l in VOICE and p >= 0.25 for l, p in r["top"])]
    sfx_hits = [(r["t"], l, p) for r in rows for l, p in r["top"] if l in SFX and p >= 0.2]
    # merge contiguous runs of the same dominant label
    runs = []
    for r in rows:
        lab = r["top"][0][0]
        if runs and runs[-1][2] == lab and r["t"] - runs[-1][1] <= a.hop + 1e-6:
            runs[-1][1] = r["t"]
        else:
            runs.append([r["t"], r["t"], lab])
    res = {"model": a.model, "win": a.win, "hop": a.hop, "duration": round(dur, 2), "windows": rows,
           "dominant_share": {k: round(v / len(rows), 3) for k, v in sorted(cnt.items(), key=lambda x: -x[1])},
           "voice_windows": len(voice_win), "sfx_hits": [{"t": t, "label": l, "p": p} for t, l, p in sfx_hits]}
    with open(os.path.join(out, "audio_tags.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    L = [f"# 声音识别（CLAP 零样本，【模型估计】）\n",
         f"- 窗口 {a.win}s / 步长 {a.hop}s，共 {len(rows)} 个窗口",
         "- 各窗口第一标签占比：" + "，".join(f"{k} {int(v * 100)}%" for k, v in res["dominant_share"].items()),
         f"- 含人声的窗口：{len(voice_win)} 个" + ("（基本没有口播/演唱）" if len(voice_win) <= max(1, len(rows) * 0.03) else ""),
         f"- 音效候选（前三标签里音效类概率≥0.2）：{len(sfx_hits)} 处" + ("（基本没有可识别的音效层）" if len(sfx_hits) <= max(1, len(rows) * 0.03) else ""),
         "\n## 分段（按第一标签合并）\n", "| 起 | 止 | 主要声音 |", "|---|---|---|"]
    for s, e, lab in runs:
        L.append(f"| {tc(s)} | {tc(e + a.win)} | {lab} |")
    if sfx_hits:
        L.append("\n## 音效候选\n")
        for t, l, p in sfx_hits[:80]:
            L.append(f"- {tc(t)}–{tc(t + a.win)} {l} ({p})")
    with open(os.path.join(out, "audio_tags.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:6]))
    print(os.path.abspath(out))


if __name__ == "__main__":
    main()
