# video-six-stage · 六阶段分析法视频拆解 Skill

让 AI 真正「看完、听完」一条视频，再把里面的镜头、运镜、转场、动效、节奏和配乐拆成**可复用的手法和参数**。然后按六个阶段做自己的视频：逆向拆解 → 视觉预设 → 多方案并行 → 自主审查 → 多维专家审查 → 能力资产化。

方法来源：抖音 @法猫learning《GPT视频拆解Skill》（整理自 OpenAI 用 GPT-6.3 Astra 制作发布片的思路）。六段提示词原文和出处见 [`references/stage-prompts.md`](references/stage-prompts.md)。本仓库在此基础上补了一套脚本，让不能直接读视频的模型（如 Claude）也能逐帧看画面、听声音。

## 它能做什么

| 脚本 | 作用 |
|---|---|
| `scripts/fetch_video.py` | 抖音分享口令或链接 → 无水印直链（`--url-only`，不下载）或无水印 MP4，默认取 1080p，附作品数据；其他站点走 yt-dlp |
| `scripts/analyze_video.py` | 抽关键帧和接触表；检测硬切和叠化、经黑、变形等软转场，每处出「前/中/后」三格图；算运动曲线、一拍几、起音点和 BPM、声画对齐；`--transcribe` 用 Whisper 转写口播 |
| `scripts/audio_tags.py` | 用 CLAP 零样本识别声音类型：人声、电子乐、钢琴、弦乐，以及嗖声、撞击、点击、快门、水滴、引擎等音效 |
| `scripts/dense_frames.py` | 把任意一段按指定帧率逐帧展开，用来看慢动作 |
| `scripts/build_breakdown_page.py` | 生成交互式拉片页：逐帧、0.1~1x 慢放、循环本段，时间轴叠波形、转场和运动曲线；含动作段详情、全片索引、技巧库、制作规则 |
| `scripts/qa_check.py` | 成片体检：掉帧、卡顿、闪烁、黑帧、冻结、音画不同步、削波、响度 |

`SKILL.md` 是给 AI 读的工作流，分三种模式：拆别人的片、做自己的片、给成片挑毛病。`references/` 里是拆解清单、六个审片角色的标准、技巧卡模板和拉片页数据格式。

## 安装

- **Claude Code**：把整个目录放到 `~/.claude/skills/video-six-stage/`。
- **Claude.ai**：把本目录打成 zip（或用 skill-creator 打成 `.skill`），到设置里的 Skills 上传。
- **其他 AI 或 Agent**（Codex、Cursor 等）：让它读 `SKILL.md`，按里面的命令调用 `scripts/` 即可。

依赖：`ffmpeg`、Python 3.9+、`numpy`、`Pillow`。

可选依赖：
- `faster-whisper`：转写口播。
- `yt-dlp`：解析或下载非抖音链接。
- `torch` + `transformers`：识别声音类型（首次运行下载约 600MB 模型）。

## 快速开始

```bash
S=scripts
# 不下载：解析无水印直链，所有脚本直接在线读流，视频不落盘
V=$(python3 $S/fetch_video.py "<抖音分享口令或链接>" --url-only -o work | tail -1)
python3 $S/analyze_video.py "$V" -o work/analysis --transcribe
python3 $S/audio_tags.py "$V" -o work/analysis
python3 $S/build_breakdown_page.py work/analysis --init    # 自动切出动作段 → segments.json
# 让 AI 看 work/analysis 里的图和 md，填写 segments.json
python3 $S/build_breakdown_page.py work/analysis           # → work/analysis/index.html（视频直接播在线直链）
```

要原片文件时，把第一行换成 `python3 $S/fetch_video.py "<链接>" -o work`。这一行会下载无水印 MP4；之后把 `$V` 换成这个文件路径，生成拉片页时加 `--copy-video`。

在线读流不占磁盘，但每个脚本都会重新拉一遍流：全套流量约是原片的 8 倍，耗时比本地文件多约 20%。抖音直链几小时后会过期，拉片页要长期保留，就用下载模式。

也可以直接对 AI 说：「用六阶段分析法拆一下这个视频 <链接>」。

## 局限

- 模型看到的是抽帧，不是连续播放的画面，运动顺不顺要结合运动曲线和逐帧图判断。
- 声音类型识别是零样本模型的估计。音乐底下压着的人声容易漏判，有没有口播以 Whisper 转写为准。
- 抖音网页接口可能改版。解析或下载失败时，直接传本地视频文件即可。
- 请只用参考视频学习手法，不要搬运原片素材。

## License

脚本和文档以 MIT 协议发布（见 `LICENSE`）。`references/stage-prompts.md` 中的六段提示词原文归原作者 @法猫learning，引用时请注明出处。
