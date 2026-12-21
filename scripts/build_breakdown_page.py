#!/usr/bin/env python3
"""生成「边看边拆」的交互式拉片页（index.html）。

两步用法：
  1) python3 build_breakdown_page.py ANALYSIS_DIR --init
       根据切点和运动曲线自动切出动作段，写 ANALYSIS_DIR/segments.json 骨架
       （每段的画面/推断/转场/声音/验证办法留空，由模型看图后填写）
  2) python3 build_breakdown_page.py ANALYSIS_DIR [--copy-video]
       读 analysis.json + segments.json，抽每段的取帧缩略图，输出 ANALYSIS_DIR/index.html

页面功能：播放器（逐帧、0.1~1x 慢放、有声/静音、循环本段）、音频波形+切点+起音点+运动曲线时间轴（点哪跳哪）、
动作段详情（画面与推断 / 转场与声音 / 验证办法 + 取帧条）、全片索引、技巧库（参数+换素材要改什么）、制作规则。
快捷键：空格 播放/暂停 · ←→ 逐帧 · Shift+←→ 切段 · L 循环本段 · M 静音 · 1-4 速度

segments.json 结构见 references/segments-schema.md。
"""
import argparse
import html
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_video as av  # noqa: E402


# ----------------------------------------------------------------- init
def auto_segments(A, max_len=3.0, min_len=0.4):
    dur = A["info"]["duration"]
    bounds = [0.0] + [c["t"] for c in A["cuts"]] + [dur]
    # merge tiny shots
    merged = [bounds[0]]
    for b in bounds[1:]:
        if b - merged[-1] < min_len and b != dur:
            continue
        merged.append(b)
    if merged[-1] != dur:
        merged[-1] = dur
    m = np.array(A["motion"]["values"])
    mfps = A["motion"]["fps"]
    ms = av.smooth(m, max(1, int(mfps / 6))) if len(m) else m
    out = []
    for s, e in zip(merged[:-1], merged[1:]):
        pts = [s]
        while e - pts[-1] > max_len and len(ms):
            target = pts[-1] + max_len * 0.75
            lo, hi = int((pts[-1] + min_len * 2) * mfps), int(min(e - min_len, pts[-1] + max_len) * mfps)
            if hi <= lo:
                break
            # split at the calmest moment near the target (动作间隙)
            win = ms[lo:hi]
            pen = np.abs(np.arange(lo, hi) / mfps - target) * (win.max() + 1e-6) * 0.3
            k = lo + int(np.argmin(win + pen))
            pts.append(round(k / mfps, 3))
        pts.append(e)
        for a, b in zip(pts[:-1], pts[1:]):
            out.append((round(a, 3), round(b, 3)))
    segs = []
    for k, (s, e) in enumerate(out):
        n = 5 if e - s > 0.6 else 3
        ft = [round(s + (e - s) * (i + 0.5) / n, 3) for i in range(n)]
        segs.append({"title": f"段落 {k + 1}", "start": s, "end": e, "chapter": 0,
                     "picture": "", "inference": "", "transition": "", "sound": "", "verify": "",
                     "frames": [{"t": t, "note": ""} for t in ft], "techniques": []})
    return segs


def init(root):
    A = json.load(open(os.path.join(root, "analysis.json"), encoding="utf-8"))
    path = os.path.join(root, "segments.json")
    if os.path.exists(path):
        sys.exit(f"{path} 已存在，不覆盖（删掉再 --init）")
    segs = auto_segments(A)
    doc = {
        "title": os.path.splitext(os.path.basename(A["info"]["file"]))[0],
        "subtitle": "",
        "summary": "",
        "chapters": [{"name": "全片", "start": 0, "end": A["info"]["duration"]}],
        "segments": segs,
        "techniques": [],
        "rules": [],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    print(f"写入 {path}：{len(segs)} 个自动动作段。下一步：看接触表/逐帧图，改段落边界、标题，填画面/推断/转场/声音/验证办法。")


# ----------------------------------------------------------------- build
def build(root, copy_video=False, video_url=None):
    A = json.load(open(os.path.join(root, "analysis.json"), encoding="utf-8"))
    S = json.load(open(os.path.join(root, "segments.json"), encoding="utf-8"))
    info = A["info"]
    fps = info["fps"]
    # frame thumbnails for every segment frame
    times = []
    for seg in S["segments"]:
        if not seg.get("frames"):
            n = 5
            seg["frames"] = [{"t": round(seg["start"] + (seg["end"] - seg["start"]) * (i + 0.5) / n, 3), "note": ""}
                             for i in range(n)]
        for fr in seg["frames"]:
            times.append((min(max(0, fr["t"]), info["duration"] - 1.5 / fps), ""))
    sf_dir = os.path.join(root, "seg_frames")
    if os.path.isdir(sf_dir):
        shutil.rmtree(sf_dir)
    got = av.extract_frames(info["file"], info, times, sf_dir, width=360, prefix="seg_frames")
    by_n = {g["frame"]: g["img"] for g in got}
    for seg in S["segments"]:
        for fr in seg["frames"]:
            n = int(round(min(max(0, fr["t"]), info["duration"] - 1.5 / fps) * fps))
            fr["frame"] = n
            fr["img"] = by_n.get(n, "")
    # video source
    if video_url:
        vsrc = video_url
    elif copy_video and not av.is_url(info["file"]):
        dst = os.path.join(root, "video" + os.path.splitext(info["file"])[1])
        if not os.path.exists(dst):
            shutil.copy2(info["file"], dst)
        vsrc = os.path.basename(dst)
    elif av.is_url(info["file"]):
        vsrc = info["file"]  # 在线直链（部分站点有防盗链，播不了就用 --copy-video 或本地文件）
    else:
        vsrc = os.path.relpath(info["file"], root)
    au = A.get("audio") or {}
    tempo = au.get("tempo") or {}
    data = {
        "doc": S,
        "fps": fps,
        "duration": info["duration"],
        "video": vsrc,
        "meta": {"size": f"{info['width']}x{info['height']}", "fps": fps, "duration": info["duration"]},
        "cuts": [c["t"] for c in A["cuts"]],
        "peaks": au.get("peaks", []),
        "onsets": [o["t"] for o in au.get("onsets", []) if o["s"] >= 0.3],
        "beats": tempo.get("beats", []) if tempo.get("confidence", 0) >= 0.2 else [],
        "bpm": tempo.get("bpm") if tempo.get("confidence", 0) >= 0.2 else None,
        "motion": A["motion"],
        "keyframes": sum(len(s["frames"]) for s in S["segments"]),
    }
    js = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = TEMPLATE.replace("__TITLE__", html.escape(S.get("title") or "拉片")).replace("__DATA__", js)
    out = os.path.join(root, "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(os.path.abspath(out))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ · 拉片</title>
<style>
:root{--paper:#f6f1e7;--card:#fffaf1;--ink:#2b2622;--muted:#8a8178;--line:#e5dccb;--red:#c8372d;--blue:#2f5fb3;--amber:#d99a1e}
*{box-sizing:border-box}
html,body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.7 -apple-system,"PingFang SC","Noto Sans SC","Microsoft YaHei",sans-serif}
.serif{font-family:"Songti SC","Noto Serif SC","Source Han Serif SC",serif}
.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-variant-numeric:tabular-nums}
header{padding:28px 28px 8px;max-width:1440px;margin:0 auto}
header h1{margin:0;font-size:34px;letter-spacing:1px;display:flex;gap:14px;align-items:baseline;flex-wrap:wrap}
header h1 em{font-style:italic;color:var(--red);font-size:22px;font-weight:400}
header p{margin:6px 0 0;color:#5b544d;max-width:900px}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}
.chip{border:1px solid var(--line);background:var(--card);padding:2px 10px;border-radius:999px;font-size:12px;color:#5b544d}
main{max-width:1440px;margin:0 auto;padding:8px 28px 20px;display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:24px;align-items:start}
@media (max-width:980px){main{grid-template-columns:1fr;padding:8px 14px 40px}header{padding:20px 14px 4px}}
.stage{position:sticky;top:12px}
@media (max-width:980px){.stage{position:static}}
.player{background:#111;border-radius:12px;overflow:hidden;box-shadow:0 6px 24px rgba(60,40,20,.12)}
video{display:block;width:100%;max-height:62vh;background:#000;object-fit:contain}
.bar{display:flex;align-items:center;gap:6px;padding:8px 10px;background:#161412;color:#eee;flex-wrap:wrap}
.bar button,.bar select{background:#2a2622;color:#eee;border:0;border-radius:6px;padding:4px 9px;font-size:13px;cursor:pointer}
.bar button:hover{background:#3a342e}
.bar button.on{background:var(--red)}
.bar .t{margin:0 6px;font-size:13px}.bar .t b{color:#ff8a7a;font-weight:500;margin-left:8px}
.bar .sp{flex:1}
canvas#tl{display:block;width:100%;height:110px;background:#1b1815;cursor:pointer}
.hint{font-size:12px;color:var(--muted);padding:6px 2px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
.legend span{margin-right:12px}.legend i{display:inline-block;width:10px;height:3px;vertical-align:middle;margin-right:4px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px}
.crumb{display:flex;justify-content:space-between;align-items:center;color:var(--muted);font-size:13px}
.crumb b{color:var(--red);font-weight:600}
.crumb button{background:none;border:1px solid var(--line);border-radius:6px;padding:0 10px;cursor:pointer;color:var(--ink)}
.panel h2{margin:6px 0 2px;font-size:26px}
.range{display:flex;justify-content:space-between;align-items:center;color:#6b635b;font-size:13px}
.range a{color:var(--red);cursor:pointer;text-decoration:none;margin-left:12px;font-weight:600}
.tabs{display:flex;gap:22px;border-bottom:1px solid var(--line);margin:12px 0 10px}
.tabs div{padding:6px 0;cursor:pointer;color:var(--muted)}
.tabs div.on{color:var(--ink);font-weight:600;border-bottom:2px solid var(--red)}
.tc p{margin:0 0 10px}.tc .k{color:var(--red);font-weight:600;margin-right:8px}
.tc .empty{color:#b3aa9f}
.strip-h{display:flex;justify-content:space-between;color:var(--muted);font-size:12px;margin-top:14px}
.strip{display:grid;grid-template-columns:repeat(auto-fill,minmax(92px,1fr));gap:6px;margin-top:6px}
.strip figure{margin:0;cursor:pointer}
.strip img{width:100%;aspect-ratio:var(--ar);object-fit:cover;border-radius:4px;border:2px solid transparent;display:block}
.strip figure.on img{border-color:var(--red)}
.strip figcaption{font-size:11px;color:var(--muted)}
.fnote{font-size:13px;color:#5b544d;margin-top:6px;min-height:1.5em}
.tags{margin-top:10px;display:flex;gap:6px;flex-wrap:wrap}
.tag{font-size:12px;background:#f1e6d3;border-radius:4px;padding:1px 8px;cursor:pointer}
.below{max-width:1440px;margin:0 auto;padding:0 28px 60px}
@media (max-width:980px){.below{padding:0 14px 40px}}
h3.sec{font-size:20px;margin:28px 0 10px;display:flex;gap:10px;align-items:baseline}
h3.sec small{font-size:12px;color:var(--muted);font-weight:400}
.index{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:16px}
.chap img{width:100%;aspect-ratio:var(--ar);object-fit:cover;border-radius:6px;cursor:pointer;max-height:200px}
.chap h4{margin:6px 0 4px;font-size:15px}.chap h4 span{color:var(--red);margin-right:6px}
.chap li{list-style:none;font-size:13px;cursor:pointer;display:flex;gap:8px;padding:1px 0;color:#4b443d}
.chap li:hover,.chap li.on{color:var(--red)}
.chap ul{margin:0;padding:0}
.lib{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card .cat{font-size:12px;color:#fff;background:var(--ink);border-radius:4px;padding:0 7px;margin-right:8px}
.card h4{margin:0 0 6px;font-size:16px}
.card table{width:100%;border-collapse:collapse;font-size:13px;margin-top:6px}
.card td{border-top:1px solid var(--line);padding:4px 4px;vertical-align:top}
.card td:first-child{color:var(--muted);white-space:nowrap;width:30%}
.card .seen{line-height:1.9}.card .seen a{color:var(--red);cursor:pointer;margin-right:4px;font-size:12px;white-space:nowrap}
.rules li{margin:4px 0}
</style>
</head>
<body>
<header>
  <h1 class="serif"><span id="title"></span><em id="subtitle"></em></h1>
  <p id="summary"></p>
  <div class="chips" id="chips"></div>
</header>
<main>
  <div class="stage">
    <div class="player">
      <video id="v" playsinline preload="auto"></video>
      <div class="bar">
        <button id="play" title="空格">▶</button>
        <button id="pseg" title="Shift+←">⏮</button>
        <button id="pf" title="←">◀︎ 帧</button>
        <button id="nf" title="→">帧 ▶︎</button>
        <button id="nseg" title="Shift+→">⏭</button>
        <span class="t mono" id="time">00:00.000<b>F0000</b></span>
        <span class="sp"></span>
        <button id="mute" title="M">有声</button>
        <select id="rate" title="1-4"><option value="0.1">0.1x</option><option value="0.25">0.25x</option><option value="0.5">0.5x</option><option value="1" selected>原速</option></select>
        <button id="loop" title="L">循环本段</button>
        <button id="fs">⛶</button>
      </div>
      <canvas id="tl"></canvas>
    </div>
    <div class="hint"><span class="mono">空格 播放/暂停 · ←→ 逐帧 · Shift+←→ 切段 · L 循环 · M 静音 · 1-4 速度</span>
      <span class="legend"><span><i style="background:#e0574b"></i>波形</span><span><i style="background:#ff3b30;width:3px;height:10px"></i>切点</span><span><i style="background:#555;width:2px;height:8px"></i>起音</span><span><i style="background:#6f9cf0"></i>运动</span></span></div>
  </div>
  <div class="panel" id="panel">
    <div class="crumb"><span class="mono"><b id="segno"></b> <span id="chapname"></span></span><span><button id="pb">←</button> <button id="nb">→</button></span></div>
    <h2 class="serif" id="segtitle"></h2>
    <div class="range"><span class="mono" id="segrange"></span><span><a id="playseg">▶ 播本段</a><a id="loopseg">循环</a></span></div>
    <div class="tabs" id="tabs"><div data-k="pic" class="on">画面与推断</div><div data-k="ts">转场与声音</div><div data-k="ver">验证办法</div></div>
    <div class="tc" id="tc"></div>
    <div class="strip-h"><span>点击画面可定位</span><span id="nframes"></span></div>
    <div class="strip" id="strip"></div>
    <div class="fnote mono" id="fnote"></div>
    <div class="tags" id="segtags"></div>
  </div>
</main>
<div class="below">
  <section class="full">
    <h3 class="sec serif">全片索引 <small id="idxinfo"></small></h3>
    <div class="index" id="index"></div>
    <div id="libwrap"><h3 class="sec serif">技巧库 <small>可复用的方法：决定质感的参数 + 换素材时要跟着改什么</small></h3><div class="lib" id="lib"></div></div>
    <div id="ruleswrap"><h3 class="sec serif">制作规则 <small>抽象出来、以后每条片子都适用的原则</small></h3><ul class="rules" id="rules"></ul></div>
  </section>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const doc=D.doc, segs=doc.segments, fps=D.fps, dur=D.duration;
const $=id=>document.getElementById(id), v=$('v');
const [mw,mh]=D.meta.size.split('x').map(Number); document.documentElement.style.setProperty('--ar',mw+'/'+mh);
v.src=D.video;
const pad=(n,w)=>String(n).padStart(w,'0');
const tc=t=>{t=Math.max(0,t);const m=Math.floor(t/60);return pad(m,2)+':'+(t-m*60).toFixed(3).padStart(6,'0')};
const fno=t=>'F'+pad(Math.round(t*fps),4);
const esc=s=>(s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const segAt=t=>{for(let i=0;i<segs.length;i++){if(t>=segs[i].start-1e-3&&t<segs[i].end-1e-3)return i}return segs.length-1};
let cur=0, tab='pic', loop=false;
// header
$('title').textContent=doc.title||'拉片'; $('subtitle').textContent=doc.subtitle||''; $('summary').textContent=doc.summary||'';
const chips=[`时长 ${dur.toFixed(1)}s`,`${fps}fps`,D.meta.size,`${segs.length} 个动作段`,`${D.keyframes} 张关键画面`,`${D.cuts.length} 处转场`];
if(D.bpm)chips.push(`≈${D.bpm} BPM`); if((doc.techniques||[]).length)chips.push(`${doc.techniques.length} 个可复用模块`);
$('chips').innerHTML=chips.map(c=>`<span class="chip">${c}</span>`).join('');
// segment panel
function renderSeg(){
  const s=segs[cur], ch=(doc.chapters||[])[s.chapter||0];
  $('segno').textContent=pad(cur+1,2)+' / '+segs.length; $('chapname').textContent=ch?ch.name:'';
  $('segtitle').textContent=s.title||''; $('segrange').textContent=tc(s.start)+' — '+tc(s.end);
  const P=(k,txt)=>`<p><span class="k">${k}</span>${txt?esc(txt):'<span class="empty">（待填写）</span>'}</p>`;
  $('tc').innerHTML= tab==='pic'? P('画面',s.picture)+P('推断',s.inference)
                   : tab==='ts'? P('转场',s.transition)+P('声音',s.sound)
                   : P('验证',s.verify);
  [...$('tabs').children].forEach(d=>d.classList.toggle('on',d.dataset.k===tab));
  $('nframes').textContent=`本段 ${s.frames.length} 张取帧`;
  $('strip').innerHTML=s.frames.map((f,i)=>`<figure data-i="${i}"><img loading="lazy" src="${f.img}"><figcaption class="mono">F${pad(f.frame,4)}</figcaption></figure>`).join('');
  [...$('strip').children].forEach(fg=>fg.onclick=()=>{const f=s.frames[+fg.dataset.i];seek(f.t,true);[...$('strip').children].forEach(x=>x.classList.remove('on'));fg.classList.add('on');$('fnote').textContent=`F${pad(f.frame,4)}  ${f.note||''}`});
  $('fnote').textContent='';
  const T=(doc.techniques||[]).filter(t=>(s.techniques||[]).includes(t.id));
  $('segtags').innerHTML=T.map(t=>`<span class="tag" data-id="${t.id}">${esc(t.category||'')}·${esc(t.name)}</span>`).join('');
  [...$('segtags').children].forEach(x=>x.onclick=()=>document.querySelector(`[data-card="${x.dataset.id}"]`)?.scrollIntoView({behavior:'smooth',block:'center'}));
  document.querySelectorAll('.chap li').forEach(li=>li.classList.toggle('on',+li.dataset.i===cur));
  draw();
}
$('tabs').onclick=e=>{if(e.target.dataset.k){tab=e.target.dataset.k;renderSeg()}};
function goSeg(i,play){cur=Math.max(0,Math.min(segs.length-1,i));renderSeg();seek(segs[cur].start+1e-3,false);if(play)v.play()}
$('pb').onclick=()=>goSeg(cur-1); $('nb').onclick=()=>goSeg(cur+1);
$('pseg').onclick=()=>goSeg(cur-1); $('nseg').onclick=()=>goSeg(cur+1);
$('playseg').onclick=()=>goSeg(cur,true);
$('loopseg').onclick=()=>{setLoop(!loop);goSeg(cur,true)};
// player
function seek(t,pause){if(pause)v.pause();v.currentTime=Math.max(0,Math.min(dur-1/fps,t));tick()}
function step(n){v.pause();seek(Math.round(v.currentTime*fps+n)/fps+1e-4,true)}
$('play').onclick=()=>v.paused?v.play():v.pause();
$('pf').onclick=()=>step(-1); $('nf').onclick=()=>step(1);
v.onplay=()=>{$('play').textContent='❚❚';raf()}; v.onpause=()=>{$('play').textContent='▶';tick()};
$('mute').onclick=()=>{v.muted=!v.muted;$('mute').textContent=v.muted?'静音':'有声'};
$('rate').onchange=e=>v.playbackRate=+e.target.value;
function setLoop(on){loop=on;$('loop').classList.toggle('on',loop);$('loopseg').textContent=loop?'取消循环':'循环'}
$('loop').onclick=()=>setLoop(!loop);
$('fs').onclick=()=>v.requestFullscreen&&v.requestFullscreen();
function tick(){
  const t=v.currentTime; $('time').innerHTML=tc(t)+'<b>'+fno(t)+'</b>';
  if(loop&&!v.paused&&t>=segs[cur].end-0.5/fps){v.currentTime=segs[cur].start;}
  else if(!loop){const i=segAt(t);if(i!==cur){cur=i;renderSeg();return}}
  draw();
}
function raf(){tick();if(!v.paused)requestAnimationFrame(raf)}
v.addEventListener('seeked',tick); v.addEventListener('loadedmetadata',()=>{resize();tick()});
document.addEventListener('keydown',e=>{
  if(['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return;
  if(e.code==='Space'){e.preventDefault();v.paused?v.play():v.pause()}
  else if(e.key==='ArrowLeft'){e.preventDefault();e.shiftKey?goSeg(cur-1):step(-1)}
  else if(e.key==='ArrowRight'){e.preventDefault();e.shiftKey?goSeg(cur+1):step(1)}
  else if(e.key==='l'||e.key==='L')setLoop(!loop);
  else if(e.key==='m'||e.key==='M')$('mute').click();
  else if('1234'.includes(e.key)){const r=[0.1,0.25,0.5,1][+e.key-1];v.playbackRate=r;$('rate').value=String(r)}
});
// timeline
const cv=$('tl'), cx=cv.getContext('2d'); let W=0,H=0;
function resize(){const r=cv.getBoundingClientRect(),dp=devicePixelRatio||1;W=r.width;H=r.height;cv.width=W*dp;cv.height=H*dp;cx.setTransform(dp,0,0,dp,0,0);draw()}
addEventListener('resize',resize);
const X=t=>t/dur*W;
const mv=D.motion.values, mfps=D.motion.fps; const mmax=mv.length?[...mv].sort((a,b)=>a-b)[Math.floor(mv.length*0.995)]||1:1;
function draw(){
  if(!W)return; cx.clearRect(0,0,W,H);
  segs.forEach((s,i)=>{cx.fillStyle=i===cur?'rgba(200,55,45,.28)':(i%2?'rgba(255,255,255,.04)':'rgba(255,255,255,.08)');cx.fillRect(X(s.start),0,X(s.end)-X(s.start),H)});
  const mid=H*0.34, amp=H*0.3, pk=D.peaks;
  cx.fillStyle='#e0574b';
  for(let i=0;i<pk.length;i++){const x=i/pk.length*W, h=Math.max(.5,pk[i]*amp);cx.fillRect(x,mid-h,Math.max(1,W/pk.length),h*2)}
  cx.strokeStyle='#6f9cf0';cx.lineWidth=1;cx.beginPath();
  for(let i=0;i<mv.length;i++){const x=X(i/mfps), y=H-4-Math.min(1,mv[i]/mmax)*H*0.3; i?cx.lineTo(x,y):cx.moveTo(x,y)} cx.stroke();
  cx.fillStyle='rgba(240,240,240,.75)'; D.onsets.forEach(t=>cx.fillRect(X(t),H*0.66,1,6));
  cx.fillStyle='rgba(120,170,255,.8)'; D.beats.forEach(t=>cx.fillRect(X(t),H*0.66+7,1,4));
  cx.fillStyle='#ff3b30'; D.cuts.forEach(t=>cx.fillRect(X(t)-1,0,2,H));
  const px=X(v.currentTime||0); cx.fillStyle='#fff'; cx.fillRect(px-1,0,2,H);
  cx.fillStyle='rgba(255,255,255,.55)';cx.font='10px ui-monospace,Menlo,monospace';
  const stp=dur<=20?2:dur<=60?5:dur<=180?15:dur<=900?60:300; for(let t=0;t<=dur;t+=stp)cx.fillText(t+'s',X(t)+2,H-2);
}
cv.onclick=e=>{const r=cv.getBoundingClientRect(),t=(e.clientX-r.left)/r.width*dur;const i=segAt(t);if(i!==cur){cur=i;renderSeg()}seek(t,false)};
// index
const chs=(doc.chapters&&doc.chapters.length)?doc.chapters:[{name:'全片',start:0,end:dur}];
$('idxinfo').textContent=`${chs.length} 个章节 · ${segs.length} 个动作段`;
$('index').innerHTML=chs.map((c,ci)=>{
  const ss=segs.map((s,i)=>[s,i]).filter(([s])=>(s.chapter||0)===ci); const th=ss[0]?ss[0][0].frames[0]?.img:'';
  return `<div class="chap">${th?`<img src="${th}" data-i="${ss[0][1]}">`:''}<h4><span class="mono">${pad(ci+1,2)}</span>${esc(c.name)}</h4><ul>${ss.map(([s,i])=>`<li data-i="${i}"><span class="mono">${s.start.toFixed(2).padStart(5,'0')}</span>${esc(s.title)}</li>`).join('')}</ul></div>`}).join('');
document.querySelectorAll('.chap li,.chap img').forEach(el=>el.onclick=()=>{goSeg(+el.dataset.i);scrollTo({top:0,behavior:'smooth'})});
// library
const lib=doc.techniques||[];
if(!lib.length)$('libwrap').style.display='none';
$('lib').innerHTML=lib.map(t=>{
  const params=Object.entries(t.params||{}).map(([k,v])=>`<tr><td>${esc(k)}</td><td>${esc(String(v))}</td></tr>`).join('');
  const swap=(t.swap||[]).map(s=>`<tr><td>${esc(s.item)}</td><td>${esc(s.from||'')} → ${esc(s.to||'')}${s.note?'<br><small>'+esc(s.note)+'</small>':''}</td></tr>`).join('');
  const seen=(t.seen||[]).map(x=>`<a class="mono" data-t="${x}">${tc(x)}</a>`).join(' ');
  return `<div class="card" data-card="${esc(t.id)}"><h4><span class="cat">${esc(t.category||'')}</span>${esc(t.name)}</h4><div>${esc(t.summary||'')}</div>
  ${params?`<table><tr><td colspan=2><b>决定质感的参数</b></td></tr>${params}</table>`:''}
  ${swap?`<table><tr><td colspan=2><b>换素材要跟着改</b></td></tr>${swap}</table>`:''}
  ${t.tools?`<table><tr><td>实现</td><td>${esc(t.tools)}</td></tr></table>`:''}
  ${seen?`<div class="seen">出现于 ${seen}</div>`:''}</div>`}).join('');
document.querySelectorAll('.seen a').forEach(a=>a.onclick=()=>{const t=+a.dataset.t;goSeg(segAt(t));seek(t,true);scrollTo({top:0,behavior:'smooth'})});
const rules=doc.rules||[]; if(!rules.length)$('ruleswrap').style.display='none';
$('rules').innerHTML=rules.map(r=>`<li>${esc(r)}</li>`).join('');
renderSeg(); resize();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="analyze_video.py 的输出目录")
    ap.add_argument("--init", action="store_true", help="生成 segments.json 骨架")
    ap.add_argument("--copy-video", action="store_true", help="把视频复制进目录，方便整体打包分享")
    ap.add_argument("--video-url", default=None, help="视频用网络地址时填")
    a = ap.parse_args()
    if a.init:
        init(a.root)
    else:
        build(a.root, a.copy_video, a.video_url)


if __name__ == "__main__":
    main()
