# auto_matchcut 人物转场：实现指南

2026-12-12。这份文档写给接手实现的 Claude Code。

**目标：** 让 `matchcut-morph` 在 `video/video.mp4 → video/movie.MOV` 这对素材上自动做出与参考成片同等质量的转场。参考成片是 `reference/target/reference_global_bg.mp4`，另有一版背景向外扩散的 `reference_front_reveal.mp4`。达到同等质量后，再推广到其他人物对。

**项目范围（重要）：**

- **只做单人物主体之间的转场**：两段视频的关键帧里各有一个主要人物，并且能检测到人脸。物体、动物、多人互换都不在范围内，不需要为它们留接口，也不需要回退路径。
- **不处理声音**：输出视频不带音轨，验收也不检查音频。参考脚本 `assemble2.py` 里的音频部分，以及参考成片里的音轨，都忽略。

**以谁为准：** 参考实现是 `reference/scripts/morph.py`（约 300 行）和 `assemble2.py` 的画面部分。本文第 4 节是它的规格摘要。两者不一致时，以代码为准。

---

## 0. 怎么用这份文档

1. **先跑通参考实现**（见第 1 节），拿到 60 帧参考过渡帧和成片。参考帧就是验收用的标准答案。
2. **按第 3 节的架构**，在包内新建 `person` 管线，作为项目今后唯一的渲染路径。M3 通过之前，不要动旧的物体变形路径；M3 通过后，把它删掉。
3. **按第 7 节的里程碑推进**，每个里程碑都必须通过第 6 节对应的验收测试，才能进入下一步：
   - M1 只做"给定 fixtures 的逐帧复现"，目标是与参考帧 PSNR ≥ 40 dB；
   - M2 再把 fixtures 换成自动分析；
   - M3 做端到端成片（无声），并把人物管线设为默认；
   - M4 删除旧路径；
   - M5 做通用化，面向其他单人物素材。
4. **不要试图"改进"参数或算法**，直到 M3 通过。参考实现里每个看起来随意的常数，都是逐帧看图调出来的（见第 5 节踩坑记录）。

---

## 1. 标准答案：`reference/`

```
reference/
  run_reference.sh            # 一键复现：run_reference.sh WORKDIR [front|global]
  scripts/morph.py            # 过渡帧渲染（标准答案）
  scripts/assemble2.py        # 拼接（其中的音频部分不用实现）
  scripts/landmarks.py        # MediaPipe face/pose（生成 analysis/landmarks.json）
  scripts/align_pts.py        # insightface 106 点 + pose 肩点 → analysis/align_pts.json
  scripts/seg.py              # MediaPipe selfie_multiclass → seg/{u,m}_{head,headneck,person}.png
  scripts/sheet.py            # 联系表
  fixtures/analysis/align_pts.json
  fixtures/seg/{u,m}_{head,headneck,person}.png
  target/reference_front_reveal.mp4, reference_global_bg.mp4
```

**运行方式**

```bash
PYTHON=/path/to/python reference/run_reference.sh /data/tmp/ref global   # 或 front
# → /data/tmp/ref/trans_global/0000.png..0059.png + meta.json
# → /data/tmp/ref/out/reference_global.mp4
```

- 依赖：numpy、scipy、opencv、ffmpeg。不需要任何人脸或分割模型，因为 fixtures 已经是模型输出。
- 已验证：在新目录里复现的 60 帧与交付成片使用的帧逐像素完全相同（max abs diff 0.0）。
- 生成参考时的环境：Python 3.12、numpy 2.5.5、scipy 1.18.1、opencv 5.1.0、mediapipe 1.4.0、insightface 2.1、onnxruntime 1.32.0。
- 仓库 `pyproject.toml` 限制 `numpy<2.3`、`mediapipe==0.10.14`。版本不同会带来极小的插值差异，所以 M1 的门槛是 PSNR 而不是逐位相等。

**参考 meta.json（global）**

| 字段 | 值 |
| --- | --- |
| `n` | 60 |
| `user_last` | 225 |
| `user_first_in_transition` | 226 |
| `film_next` | 27 |
| `res` | [1920, 1080] |
| `Tf[-1]·24` | 10.22 |

成片由三段组成，共 443 帧、14.77 s：

- 用户片 1..225（225 帧）
- 过渡 60 帧
- 电影 60p 帧 27..341，步长 2（158 帧）

**模型文件**（只在 M2 起需要，不入库，放在 `~/.cache/matchcut_morph/` 一类目录，首次使用时自动下载）

- `selfie_multiclass_256x256.tflite`：MediaPipe image_segmenter
- `pose_landmarker_heavy.task`、`face_landmarker.task`：MediaPipe
- insightface `buffalo_l`：用 `FaceAnalysis(name="buffalo_l")` 自动下载，只用 detection、landmark_2d_106、landmark_3d_68 三个模块

---

## 2. 为什么现在的效果差（诊断，供理解用）

最近一次运行是 `outputs/video_to_movie_sam_face`（SAM 2 mask + 人脸点），status 为 ok，但中段画面崩坏。根因有以下几条，前四条在参考实现里都已解决：

1. **尺度没对上。** 用整个人物 mask 的面积估尺度，B ×1.00，A 推近封顶在 `max_push_in` 1.25；而两张脸实际差 ×1.784。剩余尺度差全交给网格，中段脸被横向压扁。
2. **人脸对应点太稀。** 只有 8–9 对 MediaPipe 点。A 是侧脸（yaw ≈ 73°），B 低头（pitch ≈ −41°），MediaPipe 在这种姿态下不稳定。
3. **轮廓整体按弧长配对。** 头发、肩、衣服没有部位对应，蘑菇头被摊到肩上。
4. **全身共用一条 texture 曲线。** 头和衣服同时半透明，导致双嘴、下巴拖影；背景在 0.42–0.72 内短叠化，接近跳变。
5. **B 没裁有效区域。** 结尾带录屏黑边和直播界面文字；60p 录屏里的 3:2 pulldown 也没处理。
6. **时长和节奏。** 0.8 s 两段同时实时播放，形变速度过快，还要在运动中跟踪。

---

## 3. 架构决定

**新建人物管线取代现有的 Delaunay/LK 路径，而不是在旧路径上改。**

理由：两者的几何模型、时间轴和合成方式全都不同。

| | 现有物体路径 | 人物管线 |
| --- | --- | --- |
| 几何 | 分段仿射网格 + 翻折检测 | 全局缩放推镜 + TPS 场 |
| 时间轴 | 两段同时播放的 overlap | A 减速到静止、B 从静止加速 |
| 合成 | 一条 texture 曲线 | 头、身体、背景三层权重 |

在 `renderer.py`（987 行）上改，几乎每个函数都要动，不如新写。旧路径在 M1–M3 期间原样保留，作为对照，现有测试也继续跑；M3 通过后在 M4 里删除。

项目只面向单人物，所以：

- 关键帧里检测到多张脸时，取面积最大的那张；
- 检测不到人脸或肩点时，直接报错退出，并说明是哪一侧、哪一帧失败。不回退到其他方法。

**建议的模块划分**

```
src/matchcut_morph/person/
  __init__.py
  config.py      # PersonEdit dataclass：第 4.9 节的全部参数，默认值 = 参考值
  sources.py     # 解码（原生帧率、不缩放）、有效画面裁切、pulldown 去重 → 唯一帧序列
  analysis.py    # 关键帧上的 insightface 106 点 / bbox / pose，MediaPipe 肩点，selfie_multiclass 掩码
  geometry.py    # s、c、Sfrac、控制点（106 + 肩 + 轮廓射线）、外圈锚点、TPS 位移场
  flowinterp.py  # DIS 光流插帧（变速）
  camtrack.py    # B 的背景相似变换跟踪
  weights.py     # 有效区域、头部权重、身体揭示前沿、全局背景、虚化
  color.py       # Lab Reinhard 迁移
  render.py      # 逐帧主循环 → PNG/内存帧 + meta
  assemble.py    # 三段拼接，输出无音轨
```

**入口**

- M1–M3 期间：CLI 加 `--pipeline {object,person}`，`cli.main` 在调用 `render_morph_pair` 之前分流。M3 起默认值改为 `person`。
- M4 起：删掉 `--pipeline` 参数和旧路径，`matchcut-morph -a A -b B -o OUT` 直接走人物管线。
- 复用 `media.probe`、`media.VideoWriter`、`ffmpeg_exe()`、报告和诊断的输出目录约定。
- 人物管线不读、不写音频，编码时加 `-an`。旧的 `--mute`、`audio_mode`、`mux_crossfade_audio` 在 M4 随旧路径一起删除。
- 另外提供"fixtures 模式"：可以通过 `--set` 或 config 指定 `align_pts.json` 和 seg 目录，直接跳过分析。M1 的复现测试依赖这个模式。

**解码注意**

- `media.iter_frames` 用了 `fps=` 和 `scale=...:flags=area`，人物管线不能用它解 B：会把 60p 录屏里的重复帧混在一起，还会改变像素。
- 要按原生帧解码，相当于 `-fps_mode passthrough`，pix_fmt 用 rgb24 或 bgr24，不经过 scale。
- 第一次接入时，把管道读出的帧和 `ffmpeg ... %04d.png` 抽出的帧逐像素比一次，应该完全相同。

---

## 4. 规格（参考实现逐项说明）

### 4.1 坐标约定

- **设计坐标：** DW×DH = 1280×720，等于用户片原始分辨率。所有分析（关键点、掩码）都在设计坐标里。
- **输出：** OW×OH = 1920×1080，`so = OW/DW = 1.5`。
- **像素中心约定：** 输出像素 (X, Y) 对应的设计坐标是 `(X+0.5)·DW/w − 0.5`，见 `pix_design`。权重在 1/4 分辨率（QW×QH = 480×270）上计算，TPS 在 1/12 网格（GW×GH = 160×90）上求值，都用同一约定。
- **B 的画面：** 录屏 2796×1290。
  - 有效画面是第 60..1229 行，2.39:1。
  - 16:9 区域是第 200..2279 列，宽 2080。
  - 关键帧分析用的 B 帧，是这块区域缩放到 1280×720（INTER_AREA）。
- **B 的预缩放源（渲染用）：**
  - 取 `[60:1230, 5:2475]`，缩放到 `FWp × OH`，其中 `fsc = OW/2080`、`FWp = round(2470·fsc)`。
  - 16:9 区域在预缩放源里的 x 偏移是 `pad_o = 195·fsc`，在 1080p 下必须是整数。
  - 两侧多留的 195 源像素用于镜头运动时的采样余量，合设计坐标 `mx_ = 195/1.625 = 120`。

### 4.2 时间曲线

```
smoother(t) = t³(t(6t − 15) + 10)
ramp(t, (t0, t1)) = smoother(clip((t − t0)/(t1 − t0), 0, 1))
t_k = k/(N − 1),  N = 60,  dt = 1/30
```

### 4.3 几何：推镜 + TPS

1. **关键帧：** A 取最后一帧（用户片第 235 帧，1-based）；B 取第一帧（电影第 1 帧）。
2. **尺度与推镜中心：**
   - `s = sqrt(area(bbox_m) / area(bbox_u))`，在这对素材上为 1.784。
   - `c = (cm − s·cu)/(1 − s)`，其中 cu、cm 是两个人脸框的中心。
   - `Sfrac(e)` 是以 c 为中心、缩放 `s^e` 的变换，`S1 = Sfrac(1)`。
   - 这样推镜轨迹是一条直线，终点精确落在 B 的原始构图上，B 全程不缩放。
3. **控制点（在用户归一化坐标 q 中）：**
   - `CU = [Lu(106 点), Bu(pose 11/12 两个肩点), 轮廓射线点_u]`
   - `CM = S1⁻¹·[Lm, Bm, 轮廓射线点_m]`
4. **轮廓射线：**
   - 从各自人脸框中心出发，角度 `[-175, -150, -125, -100, -78]°`（图像坐标，y 向下，所以负角朝上），只覆盖脑后和头顶。
   - r 从 2 到 700，步长 1，在 `*_head.png`（发+脸，> 0.5）上前进，记录最后一个在掩码内的点。
   - 进入掩码后，连续 > 25 个像素在外才停止，以容忍眼镜、耳朵造成的空洞。
   - 两侧都找到交点时才成对保留。这对素材上 5 对全部有效。
5. **外圈零位移锚点：**
   - 上下两边：x 在 `[-0.6DW, 1.6DW]` 内取 15 个，y 取 −0.6DH 和 1.6DH。
   - 左右两边：y 在同范围内取 11 个、去掉两端，x 取 −0.6DW 和 1.6DW。
   - 共 48 个点，位移为 0。
6. **每帧的计算：**

   ```
   e  = ramp(t, cam)      # 推镜进度
   mu = ramp(t, mu)       # 形状进度
   G  = CU + mu·(CM − CU)
   ctrl = [G; ring]
   Mtot = Acur ∘ Sfrac(e)          # q → 设计坐标；Acur 见 4.5
   Minv = Mtot⁻¹
   qg = Minv(网格点)                # 1/12 网格
   dU = TPS(ctrl → [CU − G; 0])(qg)
   dM = TPS(ctrl → [CM − G; 0])(qg)
   ```

   - TPS 用 `RBFInterpolator(kernel="thin_plate_spline", smoothing=2.0)`。
   - dU、dM 用 `cv2.resize`（双线性）放大到全分辨率或 1/4 分辨率。
7. **采样链：**
   - 用户层：`u = q + dU`，在设计坐标里，等于用户片像素坐标。插值 `INTER_LANCZOS4`，边界 `BORDER_REFLECT_101`。
   - 电影层：
     - `p1 = S1(q + dM)`：电影第 1 帧的设计坐标；
     - `pT = Acur·p1`；
     - 源像素 = `(pT + 0.5)·so − 0.5 + pad_o`，在预缩放源上采样；
     - 插值 `INTER_CUBIC`，边界必须是 `BORDER_REPLICATE`。
   - 所有 remap 的 map 必须是 float32。
   - **掩码在 p1 处采样，不是 pT**：掩码来自第 1 帧，权重不跟随镜头。

### 4.4 时间轴：变速

1. **用户片（减速到静止）：**
   - 速度 `ru_k = 1 − ramp(t_k, (0, user_stop=0.28))`。
   - 缩放 ru，使 `Σ_{k<N−1} ru_k` 恰好等于整数 Rint（本例为 9）。
   - 从 `tau[N−1] = 234/30`（第 235 帧）倒推：`tau_k = tau_{k+1} − ru_k·dt`。
   - 于是 `tau_0` 正好落在整数帧 `235 − Rint = 226` 上，`user_last = 225`，衔接处没有插帧。
2. **用户帧插值：**
   - `user_at(tau)`：`x = 30·tau + 1`，在 floor 帧和下一帧之间用 DIS 光流插值。
   - DIS 用 `PRESET_MEDIUM`，全分辨率。
   - 插值公式：

     ```
     Aw  = remap(A, X − f·fab)
     Bw  = remap(B, X − (1−f)·fba)
     out = (1−f)·Aw + f·Bw
     ```

     INTER_CUBIC，BORDER_REFLECT_101。这是用正向流近似反向采样，复现时保持原样。
3. **B 的唯一帧（pulldown 去重）：**
   - 对 60p 第 1..79 帧，取 16:9 区域转灰度，缩到 260×146。
   - 与前一帧的平均绝对差 > 0.3 时，算一个新的唯一帧。
   - 得到 `uniq`（唯一帧 → 60p 帧号）和 `u_of_i`（60p 帧号 → 唯一帧序号）。
4. **电影片（从静止加速）：**
   - 速度 `rf_k = ramp(t_k, film_go=(0.55, 1.0))`；`Tf_0 = 0`，`Tf_k = Tf_{k−1} + rf_{k−1}·dt`（秒）。
   - 电影位置 `x = 24·Tf`（唯一帧序号）。在相邻唯一帧之间用 DIS 插值，在半分辨率上算流后放大，流乘以 2。
5. **衔接：** `film_next` = 满足 `u_of_i[i] == round(24·Tf_end + 0.8)` 的最小 60p 帧号，本例为 27。

### 4.5 B 的镜头跟踪（随 B 开始运动而移动整幅画面）

1. **检测范围：**
   - 在预缩放源上做 ORB(5000)。
   - 掩码排除人物：把 Pm 放到预缩放源坐标，阈值 > 0.3，再用直径 `0.1·OW` 的椭圆膨胀。
2. **匹配与估计：**
   - 用 BFMatcher(HAMMING, crossCheck) 把唯一帧 0 与唯一帧 j 匹配。
   - `estimateAffinePartial2D`：RANSAC，阈值 `1.5·so`。
3. **换算到设计坐标：**
   - 令 `o = (0.5·so − 0.5 + pad_o, 0.5·so − 0.5)`。
   - `Ad = [L | (L·o + t − o)/so]`。
4. **取值：** `Acur = cam_at(24·Tf_k)`，在相邻 j 之间对矩阵线性插值。
5. **作用范围：** 两层都乘 Acur，见 4.3 的 Mtot，所以未切换的 A 背景也跟着 B 的镜头动。

### 4.6 权重（1/4 分辨率计算，最后双线性放大到全分辨率）

1. **掩码：**
   - Hu、Hm 用 `*_headneck`（发 + 脸 + 身体皮肤，包含脖子）；Pu、Pm 用 `*_person`（1 − 背景）。
   - `Bm_body = erode(clip(Pm − Hm), 椭圆 9×9)`，即 B 的衣服。
   - hu、pu 在用户层坐标 u 处采样；hm、pm、bm_ 在 p1 处采样。边界取常数 0。
2. **有效区域（只在画面外衰减）：**

   ```
   dist_in = min(pTx + 120, DW + 120 − pTx, pTy, DH − pTy)
   z = clip(dist_in/30 + 1, 0, 1)
   valid = z²(3 − 2z)
   ```

3. **头部权重：**

   ```
   head = GaussianBlur(dilate(max(hu, hm), 椭圆 max(3, int(0.05·QW)|1)), σ = 0.012·QW)
   bm_  = GaussianBlur(bm_, σ = 0.006·QW)
   Wh   = ramp(t, head)·clip(head)·(1 − 1.0·clip(bm_))
   ```

4. **身体揭示前沿：**

   ```
   pers = GaussianBlur(max(pu, pm), σ = 0.015·QW)
   hc   = Mtot(G 的前 106 个点的均值)          # 换算到 1/4 分辨率
   NOISE = GaussianBlur(default_rng(3).standard_normal((QH, QW)) 转 float32, σ = 55·QW/DW)
   NOISE = NOISE / max|NOISE|
   d     = |p − hc|·(DW/QW)/hypot(DW, DH) + 0.07·NOISE − body_pri·pers
   front = dmin − soft + ramp(t, reveal)·(dmax − dmin + 2·soft)
   z  = clip((front − d)/soft, 0, 1)
   Wr = z²(3 − 2z)
   ```

5. **合成权重：**
   - front 模式：`Wq = max(Wh, Wr)·valid`
   - global 模式：`Wq = max(Wh, Wr·clip(pers), ramp(t, bg))·valid`
6. **背景虚化**（global 且 bg_blur > 0）：
   - `pad = 0.12·(b1 − b0)`，`mid = (b0 + b1)/2`。
   - `bt = ramp(t, (b0 − pad, mid))·(1 − ramp(t, (mid, b1 + pad)))`，先从 0 升到 1 再降回 0。
   - `bt > 0.01` 时：
     - `σ = bg_blur·bt`（输出像素）；
     - `bgm = resize(1 − clip(1.3·pers))`；
     - Iu、Im 各自按 bgm 与自己的高斯模糊版本混合。
7. **输出：**
   - `out = Iu·(1 − Wf) + Im·Wf`
   - 写盘 `clip(out + 0.5, 0, 255)` 转 uint8。

### 4.7 颜色与锐化（顺序：先锐化，再调色）

1. **锐化**（只作用于用户层）：e > 0.02 时，

   ```
   Iu += 0.6·e·(Iu − GaussianBlur(Iu, σ = 1.2·so·s^e/1.5))
   ```

2. **调色统计：**
   - 统计用户第 235 帧和电影第 1 帧（预缩放源的 `[:, pad_o:pad_o+OW]`）的 Lab 均值和标准差。
   - 转换用 cv2 float32 Lab：输入除以 255，L 的范围是 0..100。
3. **迁移函数：**

   ```
   ratio = clip(std_dst/std_src, [0.7, 0.9, 0.9], [1.4, 1.1, 1.1])
   lab'  = lab·(1 − amt) + ((lab − mean_src)·ratio + mean_dst)·amt
   ```

4. **两层的迁移量：**
   - Iu：`amt = 0.5·ramp(t, (0.05, 0.50))`，向电影靠拢；
   - Im：`amt = 0.5·(1 − ramp(t, (0.50, 1.0)))`，从靠拢用户逐渐回到原色。

### 4.8 拼接（`assemble2.py` 的画面部分）

1. 用户帧 1..user_last，Lanczos 缩放到输出尺寸。
2. 60 帧过渡。
3. 电影 60p 帧 film_next..341，步长 2，裁 `[60:1230, 200:2280]` 后 INTER_AREA 缩放。

编码：libx264，crf 15，preset slow，yuv420p，标注 bt709，`-an`，不带音轨。`assemble2.py` 里的音频滤镜链不用移植。

### 4.9 参数表（默认值 = 参考值；区间以过渡进度 t ∈ [0, 1] 计）

| 参数 | 值 | 含义 |
| --- | --- | --- |
| n | 60（2.0 s @ 30 fps） | 过渡帧数 |
| user_stop | 0.28 | A 在 [0, 0.28] 内减速到静止 |
| film_go | 0.55–1.0 | B 在此区间从静止加速到实时 |
| cam | 0.0–0.58 | 推镜 1 → s |
| mu | 0.20–0.58 | 形状插值 |
| head | 0.25–0.53 | 头部质感切换 |
| reveal | 0.27–0.85 | 身体/背景揭示前沿 |
| soft | 0.12 | 前沿宽度（对角线比例） |
| noise_amp | 0.07 | 前沿的有机抖动 |
| body_pri | 0.40 | 人物区域优先揭示 |
| head_grow | 0.05 | 头部区域膨胀（QW 比例） |
| excl_body | 1.0 | 头部权重里扣除 B 的衣服 |
| color_amt / color_u / color_m | 0.5 / 0.05–0.50 / 0.50–1.0 | 调色 |
| sharpen | 0.6 | 用户层反锐化 |
| valid_feather | 30 设计像素 | 有效区域衰减宽度 |
| seed | 3 | 前沿噪声 |
| warp_mask | **0**（参考脚本默认是 60，但最终版用 0） | 不把变形限制在人物区域 |
| bg_mode / bg / bg_blur | global / 0.48–0.78 / 12 px；front 模式不需要后两项 | 背景整体淡变 + 虚化 |

---

## 5. 踩坑记录（都真实发生过）

1. **头部掩码只含脸。** 用户的头发会残留在电影人物的脸上方。必须用 headneck（发 + 脸 + 颈），再加上轮廓射线对应点。
2. **头部区域没扣掉 B 的衣服。** B 的白西装会提前在下巴旁边出现一块白斑。用 `excl_body`。
3. **电影层采样越界后用了镜像填充。** 画面顶部会出现镜像的半个头。必须用 REPLICATE 加有效区域权重，并让 B 的镜头跟踪生效。
4. **有效区域遮罩在画面内就开始衰减。** 最后一帧的 W 只有 0.96，终点不等于原片。遮罩只能在画面外衰减。
5. **把变形限制在人物附近（warp_mask > 0）。** 背景里的长椅会被掰弯。保持全局 TPS 加外圈零位移锚点。
6. **cv2.remap 的 map 是 float64，或插值系数是 numpy 标量。** remap 会报错或行为异常。一律转成 float32 或 float。
7. **变量名复用。** 掩码膨胀核和循环变量都叫 k，导致帧互相覆盖。主循环里别复用 k。
8. **用 fps 滤镜处理 60p 录屏。** 重复帧被混合，变速后会抖。必须原生解码，再按 4.4 去重。
9. **在全分辨率上求 TPS。** 太慢。在 1/12 网格上求值再双线性放大即可，视觉上无差别。
10. **用视频生成模型做过渡。** 试过 Wan2.1 首尾帧生成（只得到叠化或硬切）和 SDEdit 精修（保留了引导帧的重影），都失败了。不要再走这条路。
11. **复现测试里用重新检测的关键点。** 参考 fixtures 是从 q95 JPEG 副本上检测的，重新检测会有亚像素差异。M1 必须直接读 fixtures。

---

## 6. 验收测试

把这些测试写进 `tests/test_person_reference.py`。依赖 `video/` 素材的用例在素材缺失时 `pytest.skip`。

### A1 逐帧复现（M1 门槛）

- **输入：** fixtures（`align_pts.json` + seg PNG）、原生解码帧，参数全部取默认值。
- **对照：** `run_reference.sh` 生成的 `trans_global/*.png`；front 模式也要测。
- **通过标准：**
  - 60 帧中每一帧 PSNR ≥ 40 dB，中位数 ≥ 48 dB；
  - meta 中 `user_last=225`、`user_first_in_transition=226`、`film_next=27` 完全一致；
  - `|Tf_end·24 − 10.22| < 0.01`。
- **调试建议：** 不达标时，把中间量导出后逐项比对，按依赖顺序排查：控制点 → dU/dM 网格 → Acam → 权重 Wq → Iu、Im。参考脚本的 `--debug 2` 会输出每帧的权重和两层图像。

### A2 端到端成片（M3 门槛）

- 总帧数 443，时长 14.77 s ± 1 帧；输出文件没有音频流（ffprobe 检查）。
- 过渡第 0 帧与用户第 226 帧（缩放到 1080p）的平均绝对差 < 0.5。
- 过渡最后一帧与电影第 27 帧之前的画面衔接自然；成片最后一帧等于电影第 341 帧的裁切。
- 帧差曲线（相邻帧灰度平均绝对差）在过渡区间内的最大值，不超过原片片段中位数的 1.5 倍，且没有单帧尖峰。
- 整片画面 PSNR 对 `reference/target/reference_global_bg.mp4` ≥ 38 dB，这已包含两次 x264 编码带来的损失。参考成片里的音轨不参与比较。

### A3 自动分析（M2 门槛）

- 不用 fixtures，从原视频自动生成关键点和掩码。
- **与 fixtures 比较：**
  - 106 点平均误差 ≤ 2 px，最大误差 ≤ 6 px；bbox 各边误差 ≤ 3 px；
  - 肩点误差 ≤ 5 px；
  - 三种掩码的 IoU（阈值 0.5）≥ 0.93；
  - 射线点误差 ≤ 6 px。
- **用自动结果渲染：** 与参考帧的 PSNR 中位数 ≥ 35 dB。还要生成联系表（t = 0, 0.2, 0.35, 0.45, 0.55, 0.7, 0.85, 1.0）人工检查：中段只有一双眼睛、一张嘴，头发轮廓连续，没有白斑，没有镜像头。

### A4 不回退

- M1–M3 期间：现有 `tests/` 全部通过，`--pipeline object` 的输出与改动前逐位相同。
- M4 删除旧路径之后：A1–A3 继续通过，剩余测试全部通过，`matchcut-morph --help` 里不再出现旧路径和音频相关参数。

---

## 7. 里程碑

### M1：fixtures 复现（约 1–2 天）

把 morph.py 拆进 `person/` 各模块：

- 参数进 dataclass；
- 去掉所有全局变量和硬编码路径；
- 帧来源抽象成两个接口：A 是"按 1-based 帧号取帧"，B 是"按唯一帧序号取帧"。

这一步允许保留素材相关的常数（235、2796×1290 的裁切值），但要集中放在一个 `SourceGeometry` 对象里，标注 TODO(M5)。通过 A1 即完成。

### M2：自动分析（约 1 天）

`analysis.py`：

- 在关键帧上跑 insightface 和 MediaPipe pose、selfie_multiclass，生成与 fixtures 同格式的数据。
- 分割的做法与 `seg.py` 相同：先把整帧反射填充成正方形算一次，再在以人脸为中心的方形裁切上算一次，用裁切结果覆盖对应区域。
- insightface、onnxruntime、mediapipe 作为 `pyproject` 的必需依赖（人物管线是唯一路径，不再是可选功能）。需要确认 `mediapipe==0.10.14` 的 tasks API 是否支持 ImageSegmenter 的 confidence masks，不支持就升级这个 pin。旧路径的 `--face` 如果因此失效，不用修，它会在 M4 删除。

通过 A3 即完成。

### M3：拼接成片（约 1 天）

`assemble.py` 实现 4.8（无音轨），接入 CLI，并把 `--pipeline` 的默认值改为 `person`：

```
matchcut-morph -a video/video.mp4 -b video/movie.MOV -o outputs/person_ref
```

还要输出 `report.md`，包含 s、c、Rint、film_next、相机跟踪内点数和各验收数值，以及 `contact_sheet.png`。通过 A2 即完成。

### M4：删除旧路径（约半天）

项目只需要单人物转场，旧的物体变形路径不再保留：

- 从 `person/` 出发看 import 关系，删除只被旧路径用到的模块。候选：`renderer.py`、`alignment.py`、`correspondence.py`、`mesh.py`、`tracking.py`、`foreground.py`、`background.py`、`compositor.py`、`warp.py`、`timing.py`、`camera_path.py`、`shots.py`、`face.py`、`face_extract.py`、`sam2_*.py`、`backend.py`。人物管线还在用的（如 `media.py`，M5 会用到的 `overlay.py`）保留。
- 删除 `--pipeline`、`--mute`、`--sam2`、`--face`、`--mask-*`、`--variants` 等旧参数，旧 `config.py` 里的 `MorphEdit` 由 `PersonEdit` 取代。
- 删除对应的旧测试、`pyproject` 里的 `sam2` extra，README 改写成人物转场的用法。

通过 A4 即完成。

### M5：通用化（面向其他单人物素材，每项都要保证 A1–A3 不回退）

1. **有效画面自动检测：**
   - 逐行、逐列的亮度方差找黑边；
   - 静止像素加文字检测找界面元素（可以复用 `overlay.py`）；
   - 按输出比例居中裁切，替代 60:1230、200:2280 等常数。
2. **pulldown 自动判定：** 若唯一帧占比约 40%（24p 装在 60p 里），启用去重；否则所有帧都视为唯一。阈值 0.3 要按噪声水平自适应。
3. **关键帧自动选择：** 在 A 结尾约 1 s、B 开头约 1 s 内，按 yaw/pitch 差、人脸框尺度差、清晰度打分，替代"A 最后一帧 + B 第一帧"。时间轴公式里的 235、234/30 要改成关键帧变量。
4. **朝向：** 两边 yaw 符号相反时水平翻转 B（或给出警告）。射线角度按人脸 roll 旋转。
5. **尺度的边界情况：**
   - `|log s| < 0.02`：c 不稳定，退化为平移插值；
   - `s < 1`（B 的脸更小）：改为在 B 端拉远，或对称处理；
   - s 过大（> 2.5）：给出警告，限制推镜幅度，剩余部分交给 TPS。
6. **时长自适应：** N = round(2.0·fps)；所有区间参数都以 t 计，可以直接迁移。
7. **失败处理：** 检测不到人脸或肩点时，报错退出并指出失败的一侧和帧号；多张脸时取面积最大的一张，并在报告里提示。
8. **预设：** `person_global`（默认）和 `person_front`，对应两版参考。

---

## 8. 仓库事项

- `reference/` 和 `video/` 目前未入库。`reference/target/*.mp4` 两个文件共约 32 MB，建议走 Git LFS，或者只在本地保留并加进 `.gitignore`；fixtures 很小，可以直接提交。`video/` 不入库。
- 在线版 Claude Doc（https://claude.ai/artifact/1EUcxYPo39nd4rcNstCwpM）是这份文档之前的版本，以本文件为准。
