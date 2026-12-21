#!/usr/bin/env python3
"""Download a reference video so it can be analysed locally.

Usage:
  python3 fetch_video.py "<抖音分享口令或链接 | 任意视频URL | 本地文件>" -o OUT_DIR

- Douyin (v.douyin.com / www.douyin.com / iesdouyin.com): parses the public share
  page and downloads the no-watermark MP4 plus meta.json (标题、作者、点赞收藏等).
- Other sites (B站 / YouTube / 小红书 …): falls back to yt-dlp if installed.
- Local file: just copies metadata (no download).

Prints the local video path on the last line of stdout.
Only uses curl + the Python standard library.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

MOBILE_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) AppleWebKit/605.1.15 "
             "(KHTML, like Gecko) Version/16.0 Mobile/15E148 Safari/604.1")


def curl(args, binary=False):
    cmd = ["curl", "-sS", "-L", "--max-redirs", "5", "-A", MOBILE_UA] + args
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("curl failed: " + r.stderr.decode(errors="ignore"))
    return r.stdout if binary else r.stdout.decode("utf-8", errors="ignore")


def effective_url(url):
    r = subprocess.run(["curl", "-sS", "-L", "--max-redirs", "5", "-A", MOBILE_UA,
                        "-o", os.devnull, "-w", "%{url_effective}", url], capture_output=True, text=True)
    return r.stdout.strip() or url


def extract_url(text):
    m = re.search(r"https?://[^\s，。]+", text)
    return m.group(0) if m else None


def slugify(s, n=40):
    s = re.sub(r"#\S+", "", s or "")
    s = re.sub(r"[\\/:*?\"<>|\s]+", "_", s).strip("_")
    return (s[:n] or "video")


def douyin(url, out_dir):
    final = effective_url(url)
    m = re.search(r"/(?:video|note)/(\d+)", final) or re.search(r"modal_id=(\d+)", final)
    if not m:
        raise RuntimeError(f"无法从链接中识别抖音作品 ID: {final}")
    aweme_id = m.group(1)
    html = curl([f"https://www.iesdouyin.com/share/video/{aweme_id}/"])
    m = re.search(r"window\._ROUTER_DATA\s*=\s*(\{.*?\})</script>", html, re.S)
    if not m:
        raise RuntimeError("分享页里没有 _ROUTER_DATA（抖音可能改版或触发风控），请改用手动下载后传本地文件")
    data = json.loads(m.group(1))
    item = None
    for v in data.get("loaderData", {}).values():
        if isinstance(v, dict) and v.get("videoInfoRes"):
            lst = v["videoInfoRes"].get("item_list") or []
            if lst:
                item = lst[0]
                break
    if not item:
        raise RuntimeError("分享页里没有作品数据（可能已删除/私密）")
    if item.get("images"):
        raise RuntimeError("这是图文作品，不是视频")
    play = item["video"]["play_addr"]["url_list"][0].replace("playwm", "play")
    # 分享页默认给 720p；同一个无水印接口改 ratio 能拿到更高档（实测最高 1080p）
    hi = re.sub(r"ratio=[^&]+", "ratio=1080p", play)
    meta = {
        "source": "douyin",
        "aweme_id": aweme_id,
        "desc": item.get("desc"),
        "author": (item.get("author") or {}).get("nickname"),
        "duration_s": round((item["video"].get("duration") or 0) / 1000, 2),
        "statistics": item.get("statistics"),
        "create_time": item.get("create_time"),
        "share_url": url,
    }
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{slugify(meta['desc'])}_{aweme_id}.mp4")
    data = curl([hi], binary=True)
    if len(data) < 10000:
        data = curl([play], binary=True)
    if len(data) < 10000:
        raise RuntimeError("下载到的文件过小，可能被拦截")
    with open(path, "wb") as f:
        f.write(data)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return path, meta


def ytdlp(url, out_dir):
    exe = shutil.which("yt-dlp")
    if not exe:
        raise RuntimeError("非抖音链接需要 yt-dlp：pip install yt-dlp（或手动下载后传本地文件）")
    os.makedirs(out_dir, exist_ok=True)
    tpl = os.path.join(out_dir, "%(title).40s_%(id)s.%(ext)s")
    r = subprocess.run([exe, "-f", "bv*[height<=1080]+ba/b", "--merge-output-format", "mp4",
                        "--write-info-json", "-o", tpl, "--print", "after_move:filepath", url],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-800:])
    path = r.stdout.strip().splitlines()[-1]
    return path, {"source": "yt-dlp", "share_url": url}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="分享口令/链接/本地文件")
    ap.add_argument("-o", "--out", default="teardown")
    a = ap.parse_args()

    if os.path.exists(a.src):
        print(os.path.abspath(a.src))
        return
    url = extract_url(a.src)
    if not url:
        sys.exit("没找到链接，也不是本地文件")
    try:
        if re.search(r"douyin\.com|iesdouyin\.com", url):
            path, meta = douyin(url, a.out)
        else:
            path, meta = ytdlp(url, a.out)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"下载失败: {e}")
    print(json.dumps(meta, ensure_ascii=False, indent=2), file=sys.stderr)
    print(os.path.abspath(path))


if __name__ == "__main__":
    main()
