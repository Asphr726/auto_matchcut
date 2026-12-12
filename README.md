# matchcut-morph：用主体变形把两段视频接成一段

## 人物转场（默认）

当前按示例素材的帧号、尺寸和电影裁切区域拼接。自动分析在 CPU 上运行，首次使用会下载缺少的模型，默认缓存到 `~/.cache/matchcut_morph`。

```bash
matchcut-morph -a video/video.mp4 -b video/movie.MOV -o outputs/person_ref
```

默认输出 1080p、30 fps、无音轨的 `morph.mp4`。同目录有 `report.md`、`contact_sheet.png`、`transition_meta.json` 和分析结果（`analysis/align_pts.json`、`seg/`）。
用 `--set bg_mode=front` 切换到前沿揭示背景。要跳过自动分析，可同时传入 `--set fixtures_align_pts=reference/fixtures/analysis/align_pts.json` 和 `--set fixtures_seg_dir=reference/fixtures/seg`。

## 物体转场（下文使用 `--pipeline object`）

给两段视频、各自匹配帧上的主体 mask、以及 B 的匹配帧（切入点），输出一段完整视频：

```
A 从第一帧开始播放 ──► A 的主体连续变形成 B 的主体（默认 0.8 s）──► B 从匹配帧继续播放到结尾
```

变形期间两段视频都在继续播放，不会定格。主体的形状先变，质感随后换过去；背景独立地从 A 的场景切换到 B 的场景。声音默认在变形期间由 A 交叉淡化到 B。

全部用经典 CV 实现（OpenCV / NumPy / SciPy），不训练、不生成新画面，普通 CPU 就能跑。人物五官对齐（MediaPipe）和 SAM 2 逐帧 mask 是可选功能。

---

## 安装

需要 Python 3.11 或 3.12。FFmpeg 由 `imageio-ffmpeg` 自带，不用另装。

```bash
git clone git@github.com:Asphr726/auto_matchcut.git
cd auto_matchcut
uv venv --python 3.11 && uv pip install -e .          # 或：python -m venv .venv && .venv/bin/pip install -e .

# 可选功能
# --face 的 MediaPipe 依赖已包含在基本安装中（CPU 即可）
uv pip install -e ".[sam2]"     # --sam2：SAM 2.1 逐帧 mask（建议有 GPU）
```

## 快速开始

```bash
.venv/bin/matchcut-morph --pipeline object \
    -a A.mp4 --mask-a A_mask.png \
    -b B.mp4 --mask-b B_mask.png --frame-b 1138 \
    -o out/
```

结果在 `out/morph.mp4`，同目录的 `report.md` 记录状态和各项数值。也可以用 `python -m matchcut_morph ...` 运行。

## 输入

| 输入 | 说明 |
|---|---|
| `-a / --video-a` | 第一段视频（从它切走） |
| `-b / --video-b` | 第二段视频（切入它） |
| `--frame-b N` | **B 的匹配帧**：B 自己帧率下的帧号，从 0 开始数。两段帧率不同时（如 30 vs 24 fps），程序会逐帧比对，找到画面完全相同的那一帧。也可以改用 `--time-b 秒` |
| `--frame-a N` | A 的匹配帧，默认是 **A 的最后一帧**。也可以用 `--time-a 秒`。A 在匹配帧处结束 |
| `--mask-a` | A 匹配帧上的主体 mask |
| `--mask-b` | B 匹配帧上的主体 mask |

**mask 的要求**
- 格式：PNG（白色 = 主体），也可以是 `.npy`。
- 带 alpha 通道的 PNG 会使用 alpha。
- 分辨率可以和视频不同（例如从原片 1080p 上抠的），但长宽比要和视频一致，程序会自动缩放。
- 用什么工具抠都行（SAM、Photoshop、After Effects 的 Roto 等）。不用很精确，边缘差几个像素没关系。
- 远小于主体的零碎小块会被自动去掉。

**两个主体应该大致"可以对应"**：人 ↔ 人、杯口 ↔ 月亮、车轮 ↔ 摩天轮这类，位置和大小不一样也没关系，程序会自动对齐。

## 输出

`out/` 目录下：
- **`morph.mp4`**：最终视频，H.264 / yuv420p，帧率和画面尺寸默认跟 A 一致。默认音轨为 A 的声音在变形期间交叉淡化到 B 的声音，加 `--mute` 则无声。
- `report.md` / `report.json`：
  - `status`：`ok` / `degraded` / `failed`；
  - 实际使用的过渡方式；
  - 时间轴、对齐、跟踪置信度等数值；
  - 警告信息。
- `contact_sheet.png`：输入、对齐、变形 0/25/50/75/100% 的缩略图。
- `correspondences.png`：两边主体上的对应点。
- `masks_preview.mp4`：变形段逐帧的 mask、对应点和网格，翻折的三角形会标红。
- `config_resolved.json`：实际使用的全部参数。

**时间轴**（默认值）：
- 变形占用 A 最后 0.8 s 和 B 匹配帧前的 0.8 s，两边的匹配帧同时落在变形的最后一帧。
- 所以成片里 A 是完整的；B 从"匹配帧 − 0.8 s"开始出现，之后一直播放到结尾。
- 只想要过渡附近的片段，可以用 `--pre-a 1.5 --post-b 1.5` 只保留变形前后各 1.5 s（截取范围不会越过镜头切换）。

## 常用参数

| 参数 | 作用 |
|---|---|
| `--background short_dissolve` | 背景在中段短暂叠化（默认） |
| `--background snap` | 背景在中段一帧干脆切换。**两个背景都很杂乱时推荐**，可以避免双重背景 |
| `--background object_reveal` | 新场景从变形中的主体轮廓向外扩散出来（适合圆形物体、门窗） |
| `--preset silky\|rhythmic\|portal\|zoom_morph` | 预设，见下表 |
| `--duration 0.8` | 变形时长（秒） |
| `--face` | 人物：额外对齐眼角、嘴角、鼻翼、下巴等五官点，避免中途出现两双眼睛 |
| `--sam2` | 用 SAM 2.1 逐帧传播 mask，适合主体形变大或有遮挡的情况 |
| `--max-push-in 1.25` | B 的主体比 A 大时，A 结尾最多推近多少倍；数值越大对得越准，但 A 结尾裁掉的画面越多 |
| `--pre-a S` / `--post-b S` | 只保留变形前 / 后 S 秒（默认整段） |
| `--mute` | 不加声音 |
| `--variants all` | 额外输出对照版本：三种背景、对齐硬切、整帧叠化 |
| `--set key=value` | 设置任意其它参数（见 `config.py` 里的 `MorphEdit`），例如 `--set feather_px_at_1080p=6` |
| `--inspect` | 只检查输入并打印解析后的配置，不渲染 |

| 预设 | 适合 | 设置 |
|---|---|---|
| `silky`（默认） | 相似的物体 / 人 | 0.8 s；先变形状，再变质感，背景短暂叠化 |
| `rhythmic` | 快节奏剪辑 | 0.4 s；背景卡点切换 |
| `portal` | 圆形物体、窗户、门洞 | 0.8 s；新场景从主体向外扩散 |
| `zoom_morph` | 两个主体大小很接近 | 同样的变形，外加一个穿过剪切点的镜头推拉 |

## 用 JSON 配置

参数较多时可以写成 JSON，相对路径以 JSON 所在目录为准。命令行参数会覆盖 JSON 里的同名项。

```json
{
  "video_a": "A.mp4", "mask_a": "A_mask.png",
  "video_b": "B.mp4", "mask_b": "B_mask.png", "anchor_frame_b": 1138,
  "edit": {"background_mode": "snap", "face_landmarks": "auto"}
}
```

```bash
.venv/bin/matchcut-morph --pipeline object --config pair.json -o out/
```

字段说明：
- **顶层字段**：`video_a`、`video_b`、`mask_a`、`mask_b`、`anchor_frame_b` 或 `anchor_time_b_s`，可选 `anchor_frame_a` 或 `anchor_time_a_s`、`mask_sequence_a/b`（逐帧 mask），以及 `landmarks`（手动对应点，见下）。
- **`edit`**：其余参数都放在这里。

写错参数名会直接报错，不会被悄悄忽略。

**手动对应点（可选）**：`"landmarks": {"a": [[x, y], ...], "b": [[x, y], ...]}`。坐标是归一化到 [0, 1] 的原始画面坐标，两边按顺序一一配对，用来指定"A 的这里变成 B 的那里"。

## Python 调用

```python
from matchcut_morph import config_from_dict, render_morph_pair

cfg = config_from_dict({"video_a": "A.mp4", "mask_a": "A_mask.png",
                        "video_b": "B.mp4", "mask_b": "B_mask.png", "anchor_frame_b": 1138,
                        "edit": {"background_mode": "snap"}})
report = render_morph_pair(cfg, "out/", variants=["snap"])
print(report["variants"]["morph"]["status"])
```

## 可选模型在哪台机器上跑

`--face` 和 `--sam2` 默认在本机运行（`--face` 的 MediaPipe 依赖已包含在基本安装中；`--sam2` 需安装 `sam2` extra）。如果要放到另一台机器上跑（例如 GPU 服务器），设置下面的环境变量，程序会通过 ssh/rsync 只传过去两张人脸小截图，或一小段压缩后的视频窗口加一张 mask：

| 环境变量 | 含义 |
|---|---|
| `MATCHCUT_REMOTE_HOST` | ssh 主机名（`~/.ssh/config` 里的别名）；不设就在本机运行 |
| `MATCHCUT_REMOTE_DIR` | 远程工作目录（默认 `~/matchcut_morph`） |
| `MATCHCUT_REMOTE_PYTHON` | 远程装好基本依赖的 Python（`--sam2` 另需 `sam2` extra；默认 `python3`） |
| `MATCHCUT_REMOTE_FACE_PYTHON` | 跑人脸检测用的 Python（默认同上；MediaPipe 可以单独装一个小环境） |
| `MATCHCUT_REMOTE_ENV` | 远程命令额外的环境变量，如 `"CUDA_VISIBLE_DEVICES=0 HF_HOME=/data/hf"` |

需要能免密 ssh 登录，本机要有 `rsync`。

## 原理（简要）

1. **时间轴**：变形用 A 的最后 0.8 s 和 B 匹配帧前的 0.8 s，两段同步播放。重叠段如果碰到镜头切换会自动缩短。
2. **对齐**：根据两张 mask 算出主体的中心和大小，把 B 平移、放大到 A 主体的位置。如果 B 的主体更大，就让 A 在结尾平滑推近。画面始终铺满，不露黑边。
3. **对应点（只在匹配帧上算一次）**：两个轮廓按弧长采样，用循环平移加动态规划做保序配对，再加内部点、轮廓外一圈点，以及可选的五官点。之后建立固定的三角网格。两段画面之间**不跑光流**，因为内容完全不同。
4. **视频内跟踪**：A 的点只在 A 里跟踪，B 的点只在 B 里跟踪。方法是 LK 特征点加稠密光流，拟合"仿射 + 薄板样条"平滑形变，并检查网格翻折、做最小修复。
5. **变形**：每一帧把两边当前帧都分段仿射变形到中间形状，再按纹理权重混合，和 CS180 图像 morphing 的做法相同。形状、质感、背景各有一条独立的缓动曲线。
6. **干净背景**：用同一镜头其它帧里露出的真实背景填补主体原来的位置，实在没见过的像素才做修补。
7. **合成**：在线性光空间、用预乘 alpha 合成。第一帧严格等于 A 原画面，最后一帧严格等于 B 原画面。之后 B 的镜头平滑回到原始构图。
8. **真实素材的额外处理**：
   - 烧录字幕和水印会被自动检测出来：不参与跟踪、不跟着变形，留在屏幕原位随 A 的背景淡出；
   - 字幕把 mask 切成两块时，会在字幕行内把它接上。

## 出问题时怎么办

程序不会把失败的结果当成成功的变形输出。整对素材只选一种降级方式，并在报告里写明 `status` 和原因：

| 情况 | 处理 |
|---|---|
| 缺 mask、mask 为空或覆盖整帧 | 直接硬切（failed） |
| 素材太短，或重叠段里有镜头切换 | 缩短重叠；不够就对齐后硬切 |
| 拓扑不同（多块、带洞）、网格翻折、跟踪不稳 | 主体只做平移缩放的刚性叠化（degraded） |
| 修补出来的背景露出太多 | 整帧叠化（degraded） |

## 局限

- 适合形状大致相容的一对。差别太大的一对（比如花 → 烟花）会自动降级，不会硬造几何。
- 经典跟踪假设主体在 0.8 s 内没有剧烈形变或遮挡；做不到的素材请用 `--sam2`，或自己提供逐帧 mask（`--mask-seq-a/b`）。
- 主体和镜头都完全静止时，背景只能靠修补，露出太多会按上表降级。
- 字幕检测依赖"画面在动、字幕不动"；完全静止的镜头里检测不到字幕。
- 五官对齐只在两边都检测到人脸时生效，背影或很小的脸会自动跳过，并在报告里注明。
- 阈值是在合成素材和少量真实素材上调的。换了风格的素材（夜景、快速运动、多人遮挡）请看一下 `report.md` 和 `masks_preview.mp4`。

## 测试

```bash
uv pip install -e ".[dev]" && .venv/bin/python -m pytest -q
```

测试只用程序生成的合成视频，不需要任何素材。覆盖：
- 对应点、网格、跟踪、合成、时间轴和各种降级路径；
- 字幕检测和 mask 接合；
- 整段输出和音频交叉淡化；
- 命令行；
- 输出文件格式检查。

## 第三方组件

见 [THIRD_PARTY.md](THIRD_PARTY.md)。
