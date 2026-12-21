#!/usr/bin/env python3
"""Resolve a reference video to something ffmpeg can read: a direct stream URL (default
workflow, nothing saved) or a downloaded MP4 (only when the user wants the file).

Usage:
  python3 fetch_video.py "<抖音分享口令或链接 | 任意视频URL>" --url-only   # 只解析直链，不下载
  python3 fetch_video.py "<抖音分享口令或链接 | 任意视频URL>" -o OUT_DIR     # 下载无水印 MP4

- Douyin (v.douyin.com / www.douyin.com / iesdouyin.com): parses the public share
  page -> no-watermark play URL (1080p when available) + meta.json (标题、作者、点赞收藏等).
- Other sites (B站 / YouTube / 小红书 …): falls back to yt-dlp if installed.
- Local file: printed back as is.

Prints the direct URL (--url-only) or the local path on the last line of stdout;
meta goes to stderr and OUT_DIR/meta.json. Only uses curl + the Python standard library.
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


def stream_ok(u):
    """取前 64KB 看是不是视频流（不落盘）。"""
    r = subprocess.run(["curl", "-sS", "-L", "--max-redirs", "5", "-A", MOBILE_UA, "-r", "0-65535",
                        "-o", os.devnull, "-w", "%{http_code} %{size_download} %{content_type}", u],
                       capture_output=True, text=True)
    parts = (r.stdout or "0 0 x").split()
    code, size, ctype = int(parts[0]), int(parts[1]), (parts[2] if len(parts) > 2 else "")
    return code in (200, 206) and size > 10000 and "html" not in ctype and "json" not in ctype


def douyin_resolve(url):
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
    return hi, play, meta


def douyin_url(url):
    hi, play, meta = douyin_resolve(url)
    for u in (hi, play):
        if stream_ok(u):
            meta["stream_url"] = u
            return u, meta
    raise RuntimeError("直链取不到视频流（可能被风控），改用下载模式")


def douyin(url, out_dir):
    hi, play, meta = douyin_resolve(url)
    aweme_id = meta["aweme_id"]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{slugify(meta['desc'])}_{aweme_id}.mp4")
    data = curl([hi], binary=True)
    if len(data) < 10000:
        data = curl([play], binary=True)
    if len(data) < 10000:
        raise RuntimeError("下载到的文件过小，可能被拦截")
    with open(path, "wb") as f:
        f.write(data)
    return path, meta


def ytdlp_url(url):
    exe = shutil.which("yt-dlp")
    if not exe:
        raise RuntimeError("非抖音链接需要 yt-dlp：pip install yt-dlp")
    # 只要音视频合一的单路流，ffmpeg 才能一条 URL 同时看画面、听声音
    r = subprocess.run([exe, "-g", "-f", "b[height<=1080][vcodec!=none][acodec!=none]/b", url],
                       capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError("yt-dlp 拿不到单路直链（站点音视频分离或需要登录/Referer），改用下载模式: "
                           + r.stderr[-400:])
    u = r.stdout.strip().splitlines()[0]
    return u, {"source": "yt-dlp", "share_url": url, "stream_url": u}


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
    ap.add_argument("--url-only", action="store_true",
                    help="只解析无水印直链并打印，不下载（分析脚本直接读这个 URL）")
    a = ap.parse_args()

    if os.path.exists(a.src):
        print(os.path.abspath(a.src))
        return
    url = extract_url(a.src)
    if not url:
        sys.exit("没找到链接，也不是本地文件")
    is_dy = re.search(r"douyin\.com|iesdouyin\.com", url)
    try:
        if a.url_only:
            path, meta = douyin_url(url) if is_dy else ytdlp_url(url)
        else:
            path, meta = douyin(url, a.out) if is_dy else ytdlp(url, a.out)
            path = os.path.abspath(path)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"{'解析' if a.url_only else '下载'}失败: {e}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2), file=sys.stderr)
    print(path)


if __name__ == "__main__":
    main()
