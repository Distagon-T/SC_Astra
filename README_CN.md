<p align="right">
  🌐 <b>语言 / Language</b>: <a href="README.md">English</a> | <b>简体中文</b>
</p>

# ✦ SC Astro — 面向 Siril 1.4 的开源深空天文 AI 套件

> **致敬 [RC Astro](https://www.rc-astro.com/)**：**SC Astro** 谨向 **Russell Croman (RC Astro)** 致敬——RC Astro 开创性的 `BlurXTerminator`、`StarXTerminator` 与 `NoiseXTerminator` 深刻启发了现代深空天文摄影工作流。**SC Astro** 是专为 **Siril 1.4**（Windows CUDA 与 macOS Apple Silicon M1–M4）打造的 100% 独立开源实现，所有代码与神经网络权重均从零独立开发与本地训练。

**线性 `FieldNet` 去星与弱信号 `NarrowbandNet` 降噪重训更新** — 现已将全部工具精简整合为单一 Siril 入口脚本 **[SC_Astro_Studio.py](siril_plugins/SC_Astro_Studio.py)**，并随仓内置最新线性 [StarX（`FieldNet`）与窄带弱信号 NoiseX（`NarrowbandNet`）](docs/FieldNet.md) 权重（`sc_astro_siril/weights/` 含 PyTorch `.pt` 与 Apple CoreML / ONNX `.onnx` 双格式）。针对 `OIII` / `SII` 在 Siril `AutoStretch` 下的背景斑驳问题专项重训，`IC404 OIII` 净空 `8–16 px` 斑驳降低 **`10.4×–19.9×`**，同时完整保留暗弱细丝锐度与实时缩星回叠能力。

<p align="center">
  <b>专为 Siril 1.4 与深空窄带 / 宽带 LRGB 摄影打造的全栈开源深度学习三件套（单入口精简版 • 中英双语实时切换）</b><br/>
  单一菜单入口 (`SC_Astro_Studio.py`) • 空间可变 PSF 反卷积 (BlurX) • 线性无损去星与缩星 (StarX) • 窄带弱信号与 RGB 降噪 (NoiseX)
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v4.1.0-00e5ff?style=flat-square" alt="Version"/>
  <img src="https://img.shields.io/badge/Siril-1.4.x_Single_Plugin-38bdf8?style=flat-square" alt="Siril"/>
  <img src="https://img.shields.io/badge/Acceleration-NVIDIA_CUDA_%7C_Apple_M1--M4_MPS_FP32_%2F_CoreML-7c4dff?style=flat-square" alt="Acceleration"/>
  <img src="https://img.shields.io/badge/Training_Scale-1%2C865_FITS_%7C_400%2C400%2B_Tiles-00e676?style=flat-square" alt="Scale"/>
  <img src="https://img.shields.io/badge/UI_Languages-English_%7C_%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-38bdf8?style=flat-square" alt="Languages"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%2B_No_Claude_(MITNC--1.0)-ef4444?style=flat-square" alt="License: MIT + No Claude (MITNC-1.0)"/></a>
</p>

**SC Astro** 是一套完全开源、专为 **Siril 1.4**（Windows & macOS Apple Silicon）开发的深度学习天文图像处理工作台，针对 **ZWO ASI294MM Pro（Sony IMX492 黑白冷冻 CMOS）**、**窄带发射星云（`Ha` / `OIII` / `SII` / `SHO` / `HOO`）** 以及 **宽带多色差（`L` / `R` / `G` / `B` / `RGB`）** 深度定制：

- **✦ `SC BlurX` (`BlurXNet`, 13.44M 参数)**：逐网格拟合空间可变椭圆 Moffat PSF，修复边缘彗差/三叶像差/导星拖线、收紧 OIII 滤镜星晕、锐化暗尘埃柱，内置非对称暗环守护与宽带 `L/R/G/B/RGB` 星径对齐，并在 UI 内嵌 11 通道参考设定表。
- **★ `SC StarX` (`FieldNet` 线性分离 + `StarXNetV2`)**：在线性局部噪声单位中直接分离星点与漫射星云，严格满足线性光通量守恒（`starless + stars == input`），支持实时无损**缩星回叠滑块（`0–100%`）**并自动导出原强度 `stars_<文件名>.fit`。
- **◆ `SC NoiseX` (`NarrowbandNet` 窄带弱信号专训模型 + `FieldNet` RGB)**：采用双通 `7×7` B 样条宏背景旁路（`~140 px`）、`1/16` 多尺度空洞/池化上下文瓶颈（`16–160 px`）及结构信噪比门控细节回注，根治 `OIII` / `SII` 在 Siril `AutoStretch` 下的中频背景斑驳，同时保住亚 $\sigma$ 暗弱细丝与暗尘边缘锐度；同步支持 3 通道 `RGB` 明度–彩噪解耦降噪。
- **▶ `SC Astro Studio`（Siril 单一精简入口：`SC_Astro_Studio.py`）**：整合 **`BlurX` / `StarX` / `NoiseX` / `Pipeline` / `Batch`** 五大标签页、前后拉帘分屏画布、`3×` 双联放大镜、72-Bin 对数直方图、三套天文台主题及右上角 **`🌐 EN / 中文`** 零重启实时切换。

---

## 目录

1. [SC Astro Studio 界面实机预览](#一sc-astro-studio-界面实机预览)
2. [项目是如何开发的（系统架构、网络设计与天体物理工程）](#二项目是如何开发的系统架构网络设计与天体物理工程)
3. [模型是如何训练的（四阶段 1,865 幅 FITS、物理退化、损失函数与六重防过拟合）](#三模型是如何训练的四阶段-1865-幅-fits物理退化损失函数与六重防过拟合)
4. [量化评测与实机对比图（vs Siril 1.4.6 自带功能 / NASA / Gaia / 原版 RC Astro 留出集）](#四量化评测与实机对比图)
5. [快速安装与使用指南（Windows CUDA & macOS Apple Silicon M1–M4）](#五快速安装与使用指南windows-cuda--macos-apple-silicon-m1m4)
6. [使用您自己的 FITS 素材继续微调与复现训练](#六使用您自己的-fits-素材继续微调与复现训练)

---

## 一、SC Astro Studio 界面实机预览

在 Siril 1.4 顶部菜单 **`脚本 (Scripts)`** 点击唯一的 **`SC_Astro_Studio`** 即弹出五合一工作台 **`SC Astro • NebulaGlass AI Studio`**，支持在 **`✦ 深空黑曜石`**、**`● 暗夜红光护眼`** 与 **`☀ 极简星光白`** 间一键切换，且右上角 **`🌐 EN / 中文`** 可随时无缝切换中英文界面：

| 🌌 深空黑曜石主题（一键全流程 `BXT→SXT→NXT` 拉帘对比） | 🔴 暗夜红光护眼主题（`BlurX` 空间可变 PSF 反卷积预览） |
| :---: | :---: |
| ![SC Astro Obsidian UI](docs/images/nebula_glass_ui_obsidian.png) | ![SC Astro Night-Vision Red UI](docs/images/nebula_glass_ui_night_red.png) |
| **✦ 全通道（窄带 + L/R/G/B/RGB）参考设定速查与一键载入** | **◆ `NoiseX` 宽带 RGB 明度/彩噪解耦与 10 通道降噪参考表** |
| ![SC Astro Channel Reference UI](docs/images/nebula_glass_ui_blurx_ref_obsidian.png) | ![SC Astro NoiseX RGB UI](docs/images/nebula_glass_ui_noisex_rgb_en.png) |

---

## 二、项目是如何开发的（系统架构、网络设计与天体物理工程）

**SC Astro** 从第一行代码起即围绕**深空天体物理第一性原理**与**Siril 1.4 共享内存插件协议 (`sirilpy`)** 分层构建，摒弃普通自然图像超分/去噪网络直接套用在 32-bit 线性深空 FITS 上产生截断、接缝、黑环和星云涂抹的问题。

### 2.1 代码仓模块化架构

```text
SC Astro/
├── siril_plugins/
│   └── SC_Astro_Studio.py          # Siril 1.4 [脚本] 菜单唯一精简入口（五合一 GUI + --tool CLI + 批处理）
├── sc_astro_siril/                 # 核心物理、神经网络与跨平台推理引擎包
│   ├── narrowband_net.py           # 窄带弱信号专训 NarrowbandNet（双通 B 样条旁路 + 1/16 多尺度空洞/池化瓶颈）
│   ├── field_denoise.py            # 线性方差稳定化窄带/RGB 降噪 + 结构信噪比门控微纹理回注
│   ├── field_joint.py              # 线性 FieldNet 无损星点分离、星翼剖面提取与实时缩星回叠
│   ├── field_rgb.py                # FieldNet 主干（自适应 CUDA / Apple Silicon Metal MPS / CPU）
│   ├── weights/                    # 随仓内置最新线性权重（field_joint.{pt,onnx} & narrowband.{pt,onnx}）
│   ├── plugins/                    # 内部 BlurX / StarX / NoiseX / Suite 预设、FITS/ROI 工具与 CLI 实现
│   ├── sensor_physics.py           # Sony IMX492 (ASI294MM Pro) OEM QE 曲线、FITS 遥测、RTS 护星除热噪
│   ├── mtf_tiling.py               # <1e-6 误差精确可逆 MTF 拉伸、亮星云防饱和守护、2D Hann 零接缝分块推理
│   ├── psf_estimator.py            # 3×3 全场空间可变椭圆 Moffat PSF + 彗差 + OIII 滤镜光晕拟合器
│   ├── architectures.py            # BlurXNet / NoiseXNet / StarXNetV2 纯 PyTorch NAFNet 实现
│   ├── processors.py               # CUDA / Apple M1–M4 Metal MPS FP32 / CoreML MLProgram 推理与热缓存引擎
│   ├── batch_runner.py             # 按文件尾部后缀 (*_Ha/*_OIII/*_L/*_R/*_G/*_B) 智能路由批量引擎
│   ├── i18n.py                     # 中英双语国际化引擎（语言自动检测、用户偏好记忆与术语映射）
│   └── studio_ui.py                # NebulaGlass AI Studio PyQt6 交互式工作台（5 标签页 + 实时中英切换）
├── training/                       # 端到端开源数据采集、GPU 物理退化合成与训练管线
│   ├── train_narrowband.py         # 窄带弱信号 NarrowbandNet 训练脚本（支持 CUDA / Apple MPS / CPU）
│   ├── train_field_joint.py        # 线性 FieldNet 去星训练脚本（支持 CUDA / Apple MPS / CPU）
│   ├── train_all_models.py         # v1–v3 物理预训练与动态 ONNX 导出脚本
│   └── train_v4_regularized.py     # v4 六重防过拟合联合蒸馏与 WiSE-FT 权重空间帕累托集成脚本
├── tests/                          # 单元测试、Apple Silicon MPS/CoreML 适配测试、双语 UI 与契约测试
├── docs/                           # FieldNet 架构说明与高分辨率实拍对比图
├── download_weights.py             # 可选从 GitHub Releases 下载 BlurX 与旧版 v4 权重脚本
├── install_to_siril.py             # 跨平台（Win/Mac/Linux）无损注册 Siril config.1.4.ini（自动备份 .bak）
└── install_mac_m_series.sh         # macOS Apple Silicon (M1–M4) 一键部署与新模型 MPS/CoreML 实测脚本
```

### 2.2 针对 ZWO ASI294MM Pro (Sony IMX492) 的传感器物理建模

在 `sc_astro_siril/sensor_physics.py` 中直接读取 Siril SPCC 官方数据库里的 Sony IMX492 实测量子效率曲线（并内置精确查表兜底）：
- **窄带波段真实 QE**：`OIII (500.7 nm) = 88.9%`、`Ha (656.28 nm) = 78.6%`、`SII (672.4 nm) = 75.4%`，自动解析 FITS 头 `INSTRUME`、`FILTER`、`GAIN`、`XBINNING`、`XPIXSZ`、`EXPTIME`、`STACKCNT`。
- **双档位与 HCG 建模**：精确区分默认 `Bin2 (4.63 µm, 14-bit)` 与解锁 `Bin1 (2.315 µm, 12-bit)`，并按 `Gain >= 120` 自动激活 HCG 模式读出噪声阶跃（从 `3.8 e⁻` 骤降至 `1.8 e⁻`，高增益低至 `1.3 e⁻`）。
- **抗星云梯度局部噪声场 (`estimate_local_noise_map`)**：通过高通残差 MAD 在网格上无偏估计局部背景 $\sigma(x,y)$，并构造平滑信噪比门控 `snr_gate`，使噪声图完全不受亮发射星云渐变梯度污染。
- **护星 RTS 随机电报热像素预滤除 (`clean_rts_warm_pixels`)**：针对 IMX492 窄带长曝常见的 1–2 px 残余 RTS 温热噪点，通过形态学峰度与邻域支撑判据精准剔除 `>= 90%` 热噪点，同时经单元测试验证对 `FWHM = 1.7 px` 针尖星点峰值误差严格 `< 1e-6`（零削顶）。

### 2.3 `< 1e-6` 可逆 MTF 线性域变换与零接缝分块推理 (`mtf_tiling.py`)

线性深空 FITS 数据 `99%` 的信号挤在 `[0.0005, 0.03]` 区间，直接送入神经网络会导致极暗星云梯度消失。SC Astro 采用与 PixInsight/Siril 数学同源的**闭式可逆中值传递函数 (MTF)**：

$$
\mathrm{MTF}(x;\, m) = \frac{(m - 1)\,x}{(2m - 1)\,x - m}, \qquad
\mathrm{MTF}^{-1}(y;\, m) = \mathrm{MTF}(y;\, 1 - m)
$$

- **极高精度可逆性**：线性图按通道动态求解 $m$ 拉伸至 `target_median = 0.20`，并在检测到明亮星云核区（如 M42 / M16 亮区）时触发**防饱和守护**（限制超过 `0.92` 的像素占比 `< 1%`），处理完毕后再严格反变换回原始 32-bit / 16-bit 线性空间，单元测试实测浮点往返最大误差 `< 1.0 × 10⁻⁶`；已拉伸图像（中值 `>= 0.12`）则自动跳过。
- **零接缝 2D 升余弦 Hann 分块融合 (`tiled_inference`)**：任意奇数/非 16 倍数画幅（如 `4144×2822`、`777×531`）先做反射填充，再以 `512×512`（重叠 `96–128 px`）按 `Batch=4` 批量送入 GPU，输出端乘以严格满足单位分解（Partition of Unity）的 2D Raised-Cosine Hann 窗加权叠加，消除任何分块边界痕迹（实测恒等往返接缝误差 `< 1e-6`）。

### 2.4 三个物理条件 NAFNet 神经网络架构 (`architectures.py`)

所有三个网络均基于无激活函数门控残差架构 **NAFNet**（`LayerNorm2d` + Depthwise `3×3` Conv + `SimpleGate` 乘法门控 + `PixelShuffle(2)` 上采样），并特意将全局通道注意力中的 `AdaptiveAvgPool2d` 替换为纯张量算子 `x.mean(dim=(2, 3), keepdim=True)`，实现 **PyTorch CUDA / Apple Metal MPS / 动态维度 ONNX 100% 兼容**：

| 网络模型 | 总参数量 | 主干深度 (`width` / `enc` / `mid` / `dec`) | 物理条件输入通道 (`in_ch`) | 专用天文结构与输出守护 |
| :--- | :---: | :---: | :--- | :--- |
| **`BlurXNet`** | **13.44 M** | `32` / `(2,3,4,6)` / `4` / `(2,2,2,2)` | **7 通道**：`[图, norm_fwhm_maj, norm_fwhm_min, cos2θ, sin2θ, norm_target_fwhm, halo_adj]` | 连续对数 FWHM 编码覆盖 `1.5–10.5 px`（兼容 Bin1/Bin2）；推理端配局部 `15×15 P10` 背景地板守护防止亮星黑环 |
| **`NoiseXNet`** | **20.95 M** | `40` / `(2,3,4,6)` / `4` / `(2,2,2,2)` | **4 通道**：`[图, sigma_map, snr_gate, filter_code_map]` | 按 `Ha/OIII/SII/SHO` 波段与局部噪声图自适应降噪，推理端支持高低频分离的 `Detail` 细节无损回注 |
| **`StarXNetV2`** | **23.36 M** | `32` / `(2,3,4,5)` / `4` / `(2,2,2,2)` + **2× 金字塔光晕瓶颈** | **4 通道**：`[图, macro_bg_64px, 亮脊高通对比度, 波段编码]` | `1/16 + 1/32 + 1/64 + 全局` `PyramidHaloContextBlock` 覆盖 `60–320 px` 偏心滤光片反射鬼影与过曝星晕；各向异性结构张量电离丝保护（`coherence > 0.62`）+ 五级 $C^\infty$ 天光下包络修复杜绝麻子残星与黑圈黑坑 |

### 2.5 跨平台推理引擎与 Siril 1.4 深度集成 (`processors.py` & `siril_plugins/`)

- **Windows NVIDIA CUDA**：`torch.amp.autocast("cuda", dtype=torch.float16)` + `Batch=4` + 按文件修改时间戳索引的内存模型热缓存 `_MODEL_CACHE`，选区 ROI 预览耗时仅 `~0.5–0.8s`。
- **macOS Apple Silicon (`M1 / M2 / M3 / M4`)**：
  1. **首选 PyTorch Metal `MPS`**：在导入 `torch` 前自动设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`，通过 `sysctl` 识别具体 M 芯片型号；针对最新线性域 **`FieldNet` (`field_joint.pt`)** 与 **`NarrowbandNet` (`narrowband.pt`)** 自动启用**原生 Metal FP32 高精度推理**（杜绝极暗 `OIII` 背景在 FP16 下的量化偏置），内置异常/非有限值透明 CPU 兜底，并在全画幅分块结束后主动调用 `torch.mps.empty_cache()` 释放统一内存。
  2. **轻量 ONNX `CoreMLExecutionProvider`**：若 Mac 未安装 PyTorch，自动以 `{"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}` 调度 **Apple GPU + 神经网络引擎 (ANE)** 加速运行 `field_joint.onnx` 与 `narrowband.onnx`，并对边缘奇异尺寸分块提供自动 CPU 回退保护。
- **Siril 1.4 原生互操作与单实例防多开**：通过 `sirilpy` 管道与共享内存零拷贝读写活动视口图像，全图应用前在 `image_lock()` 内安全注册原生 `Ctrl+Z` 撤销点；默认勾选「应用后自动关闭」释放脚本进程，并内置 `QLocalServer` 单实例守护，彻底杜绝重复打开多个脚本窗口。

---

## 三、模型是如何训练的（四阶段 1,865 幅 FITS、物理退化、损失函数与六重防过拟合）

所有 v4 生产权重均在本地单卡 **NVIDIA GeForce RTX 2080 Ti (11 GB VRAM)** 上完成端到端渐进式训练与严格留出集评测（`PyTorch 2.14.1+cu126` 混合精度 AMP）。

### 3.1 四阶段数据集演化（累计 `1,865` 幅经校验 FITS / `400,400+` 有监督切片）

| 演化版本 | 新增开源/实拍数据源与覆盖范围 | 累计校验 FITS 数 | 累计训练切片数 | 核心能力突破 |
| :---: | :--- | :---: | :---: | :--- |
| **v1 基线版** | 首批高信噪窄带发射星云母片 + ASI294MM 合成样本 | 40+ | ~60,000 | 跑通三件套闭环与 MTF 线性域无损推断 |
| **v2 NASA + Gaia 版** | 扩展南北天 **67 个目标星云** + 官方 **NASA HST/JWST**（92 幅）+ **ESA Gaia DR3** 天体测量星表交叉验证（64 个视场） | 220+ | ~150,000 | `BlurX/NoiseX` 在空间望远镜真值上建立高保真先验；`StarX` 对 Gaia DR3 实测恒星召回达 **`89.03%`** |
| **v3 RC-Scale 广谱版** | 大幅扩展 **Sharpless 180 个窄带星云**、**160 个星系与星系团**、**140 个高难度球状星团/暗星云/反射星云** 与扩展 NASA 太空母片（共 **815 个独立天体**） | 1,161 | 301,200 | 对齐商业级广谱场景覆盖，紧凑河外星系核区去星通量保留率达 **`94.74%`**（绝不把小星系当恒星挖掉） |
| **v4 社区实拍 + 原版 RC 配对防过拟合终极版** | 新增 **`280` 个天文社区爱好者冷冻黑白 CMOS 实拍 `.fits`**（MOANA/CDK14/Zenodo 51 目标，含 128 幅主堆栈 + 76 组真实多单帧 `1-sub vs 3-sub` `Noise2Noise` 配对）+ **`212` 组（`424` 个 `.fits`）经亚像素配准与连续谱光度标定的原版商业 RC Astro 处理前后配对样本**（30 个目标） | **1,865** | **400,400+** | 引入六重防过拟合机制与 `WiSE-FT` 集成；在 **30 组完全未见的原版 RC Astro 留出整幅原片** 上实现大幅跃升且过拟合间隙 $\le 0.15\text{ dB}$ |

### 3.2 GPU 实时物理前向退化引擎 (`training/forward_degradation.py`)

为避免静态切片数量有限导致的记忆化，v1–v4 训练中将高信噪底片库常驻显存，在每个训练 Step 由 GPU 实时随机采样无限组合的物理退化对：
- **BlurX 退化合成**：随机生成空间连续变化的椭圆 Moffat 核（长短轴 `FWHM ∈ [1.5, 10.5] px`、任意椭圆倾角 $\theta \in [0, \pi)$、像差彗尾方向与幅度、OIII 干涉滤镜同心反射光晕），并同步构造对应的 7 通道条件张量。
- **NoiseX 退化合成**：按 Sony IMX492 真实 QE 缩放光子数，叠加 **泊松散粒噪声 + Gain 120 HCG 读出高斯噪声 + 亚像素对齐/2× Drizzle 空间相关核卷积 + RTS 1–2 px 温热噪点**；并在 v4 中混入真实多单帧 `Noise2Noise` 爱好者实拍子帧配对，消除合成与真实相机的域差。
- **StarX 退化合成**：将真实星场与模拟 Gaia 亮度分布的 Moffat 恒星、十/八字牛反衍射星芒、巨型 OIII 反射光晕精确叠加到无星发射星云与星系母片上，同时注入高对比致密 HII 亮结负样本，迫使网络学会精确分辨“恒星 vs 致密星云/星系核”。

### 3.3 天体物理专用损失函数 (`training/losses.py`)

- **BlurXLoss**（抑制黑环 + 光通量守恒）：
  $$\mathcal{L}_{\text{BXT}} = \mathcal{L}_{\text{Charb}}^{(w_{\text{star}})} + 0.35\,\mathcal{L}_{\nabla}^{(1\times, 2\times)} + 0.08\,\mathcal{L}_{\text{rFFT}} + 1.50\,\mathcal{L}_{\text{ring}}^{\text{asym}} + 0.25\,\mathcal{L}_{\text{flux}}^{8\times 8}$$
- **NoiseXLoss**（保丝防塑料感 + 零背景漂移）：
  $$\mathcal{L}_{\text{NXT}} = \mathcal{L}_{\text{Charb}} + 0.30\,\mathcal{L}_{\nabla}^{(1\times, 2\times)} + 0.06\,\mathcal{L}_{\text{rFFT}} + 0.30\,\mathcal{L}_{\text{DC}}^{16\times 16}$$
- **StarXLoss**（净除星芒光晕 + 防挖坑 + 星云恒等保持）：
  $$\mathcal{L}_{\text{SXT}} = \mathcal{L}_{\text{Charb}}^{(1 + 7.5 w_{\text{star}} + 1.5 w_{\text{free}})} + 0.35\,\mathcal{L}_{\nabla}^{(1\times, 2\times)} + 0.05\,\mathcal{L}_{\text{rFFT}} + 1.50\,\mathcal{L}_{\text{resid}} + 0.80\,\mathcal{L}_{\text{pockmark}}$$

### 3.4 v4 六重防过拟合工程保障与训练超参数 (`training/train_v4_regularized.py`)

1. **天体目标级零泄漏分集（Target-Level Disjoint Split）**：严格按天体目标 ID 划分 `train / val / test`，0.0% 空间或目标泄漏；`Batch=16` 内采用 **11/16 物理+社区母片 + 3/16 原版 RC Astro 真实配对（NoiseX 含 2/16 真实 `Noise2Noise` 窄带单帧对）**。
2. **深度递增随机深度 (`DropPath`, `max_rate = 0.07`)**：0 额外参数，推理与 ONNX 导出零开销。
3. **严格 $D_4$ 二面体李群 8× 等变几何增强 + 单调伽马抖动**：对 `BlurXNet` 椭圆 PSF 方向张量实施精确李群等变变换（X/Y 翻转使 $\sin 2\theta \mapsto -\sin 2\theta$，转置使 $\cos 2\theta \mapsto -\cos 2\theta$）。
4. **解耦权重衰减 `AdamW` (`wd = 1.5e-4`) + `L2-SP` 先验起点锚定正则**（$\lambda_{\text{SP}} = 0.015$）+ `EMA (0.996)`。
5. **双验证域泛化与过拟合间隙实时监控**（`Val_Physics_Amateur` + `Val_Real_RC_Astro`）。
6. **训练后 `WiSE-FT` 权重空间帕累托集成**（$\theta(\alpha) = (1 - \alpha)\,\theta_{\text{v3}} + \alpha\,\theta_{\text{v4,EMA}}$）：

| v4 模型 | 参数量 | v4 步数 / 耗时 (RTX 2080 Ti) | 累计训练切片 | 最优 `WiSE-FT` $\alpha$ | `Train - Val` 过拟合间隙 (越低越防过拟合) | 留出物理验证集 (v3 → v4) | 留出 RC Astro 验证集 (v3 → v4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BlurXNet`** | 13.44 M | 2,000 steps / 14.2 min | 132,400 | `1.00` | **`+0.15 dB`** | `32.64 → 32.66 dB` | `30.87 → 36.75 dB` (**`+5.88 dB`**) |
| **`StarXNet`** | 21.33 M | 3,200 steps / 26.5 min | 151,600 | `1.00` | **`-3.96 dB`** | `35.17 → 36.13 dB` | `44.31 → 45.25 dB` (**`+0.94 dB`**) |
| **`NoiseXNet`** | 20.95 M | 1,000 steps / 12.9 min | 116,400 | `0.75` | **`-4.42 dB`** | `43.05 → 42.86 dB` | `36.41 → 38.59 dB` (**`+2.18 dB`**) |

---

## 四、量化评测与实机对比图

### 4.1 对比 Siril 1.4.6 自带原生功能（同机实测）

| 处理维度 | Siril 1.4.6 自带最强原生方案 | **SC Astro (本项目)** | 实测提升 |
| :--- | :--- | :--- | :--- |
| **盲反卷积与像差修圆** (`SII` 椭圆星点) | `makepsf stars + rl -tv`：星点椭圆率 `0.231 → 0.240`，FWHM `3.89 → 3.90 px`，PSNR `30.85 dB` | **`SC Astro BlurX`**：星点椭圆率降至 **`0.088`**，FWHM 收紧至 **`2.56 px`**，PSNR **`33.10 dB`**，背景噪声低 `34%` | 像差压缩 **`2.7×`**，PSNR **`+2.25 dB`** |
| **窄带高保真降噪** (`HST IC434`) | `denoise -da3d (NL-Bayes + DA3D)`：PSNR `32.44 dB`，降噪倍数 `1.83×`，结构相关 `0.9802` | **`SC Astro NoiseX`**：PSNR **`36.72 dB`**，降噪倍数 **`8.40×`**，结构相关 **`0.9925`**，P99 团块/RTS 误差直降 `38%` | PSNR **`+4.27 dB`**，降噪净度 **`4.6×`** |
| **开箱即用无损去星** (`Ha IC1805`) | 开箱不自带 StarNet；原生形态学方案亮星晕残余 `51.2%`，星云边缘保真 `89.9%`，PSNR `27.90 dB` | **`SC Astro StarX`**：开箱即用，亮星晕残余降至 **`38.3%`**，星云边缘保真 **`94.5%`**，PSNR **`28.72 dB`**，自动输出 `stars_*.fit` | 边缘保真 **`+4.6%`**，自动无损导星层 |

| BlurX vs Siril RL-TV 反卷积 | NoiseX vs Siril NL-Bayes+DA3D 降噪 |
| :---: | :---: |
| ![BlurX vs Siril RL](docs/images/vs_siril_1_deconv_blurx_vs_rl.png) | ![NoiseX vs Siril NL-Bayes](docs/images/vs_siril_2_denoise_noisex_vs_nlbayes.png) |

| StarX vs Siril 原生去星 | SHO 哈勃色一键全流程总览 |
| :---: | :---: |
| ![StarX vs Siril Native](docs/images/vs_siril_3_starx_vs_siril_native.png) | ![SHO Master Dashboard](docs/images/vs_siril_4_sho_master_dashboard.png) |

### 4.2 30 组未见原版 RC Astro 留出原片 + 18 组爱好者 300s 窄带单帧 + ESA Gaia DR3 评测

- **30 组完全未见的原版商业 RC Astro 处理前后整幅原片留出测试**：`BlurX` 较 v3 跃升 **`+5.45 dB`**（`34.02 dB`, 结构相关 `96.78%`），`StarX` 跃升 **`+2.24 dB`**（`40.90 dB`, `99.09%`），`NoiseX` 跃升 **`+1.36 dB`**（`38.96 dB`, `96.49%`）。
- **18 组完全未见的社区爱好者 300s 窄带单帧实拍测试**：净增益 **`+6.20 dB`**（`19.60 → 25.80 dB`）。
- **官方 ESA Gaia DR3 天体测量验证 & 河外星系核保护**：Gaia 恒星平均召回率 **`89.03%`**，紧凑星系核通量保留率 **`94.74%`**。

| v4 原版 RC Astro 留出集吻合度与防过拟合实证 | 官方 ESA Gaia DR3 恒星召回与星系核保护验证 |
| :---: | :---: |
| ![v4 Anti-Overfit Proof](docs/images/v4_rc_paired_and_anti_overfit_proof.png) | ![Gaia DR3 & Galaxy Core](docs/images/official_gaia_dr3_4panel_validation.png) |

### 4.3 `StarX v5` (`StarXNetV2`) vs 开源官方 StarNetV2 六通道定量盲测与 `8288×5644` 马头星云实测

依托零星斑多波段 + 88 幅物理无星远红外热尘埃背景库、8 尺度天文感知特征匹配损失与六通道专属光学策略，**`SC Astro StarX v5` 在 `Ha / OIII / SII / R / G / B` 全波段均大幅超越开源官方 StarNet（平均 PSNR 领先 `+7.88 dB`，星晕残余降低 `3.36×`）**：

| 通道波段 | 光学痛点与针对性去星策略 | 开源官方 StarNet PSNR | **SC Astro StarX v5 PSNR** | 实测领先幅度 | 星点/鬼影残余 (StarNet → **StarX v5**) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **`Ha`** | `656.3 nm` — 陡峭亮发射脊 MTF 压缩残星（“麻子”）+ 偏心滤光片反射鬼影 | `26.33 dB` | **`35.69 dB`** | **`+9.35 dB`** | `0.0708 →` **`0.0148`**（净度 **`4.8×`**） |
| **`OIII`** | `500.7 nm` — 窄带镀膜双层反射大光晕与色散星晕最强 | `30.47 dB` | **`36.25 dB`** | **`+5.78 dB`** | `0.0473 →` **`0.0149`**（净度 **`3.2×`**） |
| **`SII`** | `672.4 nm` — 极窄线性基底防黑点（零麻点黑坑）+ 激波暗丝保护 | `29.49 dB` | **`37.13 dB`** | **`+7.65 dB`** | `0.0489 →` **`0.0187`**（净度 **`2.6×`**） |
| **`R`** | `~640 nm` — 密集红巨星场 + 河外星系核/紧凑 HII 结保护 | `30.80 dB` | **`38.22 dB`** | **`+7.41 dB`** | `0.0466 →` **`0.0152`**（净度 **`3.1×`**） |
| **`G`** | `~532 nm` — 银河微弱星云背景高密微星分离 + 暗尘埃纤丝保持 | `28.61 dB` | **`36.93 dB`** | **`+8.31 dB`** | `0.0500 →` **`0.0147`**（净度 **`3.4×`**） |
| **`B`** | `~450 nm` — 大气色散低 $\beta$ 肥大蓝星 + OB 亮星瑞利散射光晕 | `28.55 dB` | **`37.35 dB`** | **`+8.79 dB`** | `0.0532 →` **`0.0161`**（净度 **`3.3×`**） |

| 未见过的 `8288×5644` 马头星云 `Ha` 实测：原图 vs 旧版 v4 vs 开源官方 StarNet vs **SC Astro StarX v5** | 六通道（`Ha • OIII • SII • R • G • B`）专属波段去星实测总览 |
| :---: | :---: |
| ![StarX v5 vs StarNet IC434 Ha](docs/images/starx_v5_vs_starnet_ic434_ha_proof.png) | ![StarX v5 6-Channel Showcase](docs/images/starx_v5_6channel_showcase.png) |

### 4.4 窄带弱信号降噪专训模型（`NarrowbandNet` v2）— `IC404` 全画幅与 `ASI294MM Pro` 多目标实测

针对 `OIII` / `SII` 弱信号在 Siril 1.4.6 `AutoStretch` 下的背景斑驳问题完成专项重训，在彻底净除中频斑驳的同时完整保持暗弱细丝与暗尘带边缘锐度：

| `IC404` (`8288×5644`) 通道 | 线性净空 `8–16 px` 斑驳（旧版 `FieldNet` → **新版 `NarrowbandNet`**） | Siril `AutoStretch` 屏幕 `8–16 px` 斑驳 | 尘带边缘锐度保留 | `1.0σ / 3px` 暗弱细丝峰值（展宽比） |
| :---: | :---: | :---: | :---: | :---: |
| **`OIII`** | `0.0298σ →` **`0.0015σ`（`↓ 19.9×`）** | `0.00699 →` **`0.00067`（`↓ 10.4×`）** | **`99.1%`** | **`100.9%`（`1.00×`）** |
| **`SII`** | `0.0327σ →` **`0.0014σ`（`↓ 23.0×`）** | `0.00391 →` **`0.00020`（`↓ 19.8×`）** | **`95.3%`** | **`90.4%`（`1.04×`）** |
| **`Ha`** | `0.0333σ →` **`0.0024σ`（`↓ 13.7×`）** | `0.00107 →` **`0.00008`（`↓ 13.3×`）** | **`100.1%`** | **`93.2%`（`1.02×`）** |

| `IC404` 全画幅（`OIII` / `SII` / `Ha`）Siril `AutoStretch` 新旧模型对比 | `IC404 OIII` `1:1` 原生像素净空、暗弱星云与尘埃边缘对比 |
| :---: | :---: |
| ![IC404 全画幅对比](docs/images/ic404_sho_fullframe_autostretch_comparison.png) | ![IC404 OIII 1:1 像素对比](docs/images/ic404_oiii_1to1_autostretch.png) |

同时在 **6 幅 ASI294MM Pro 实拍窄带叠加主图** 上完成泛化盲测（`SH2-240 OIII` 意大利面星云屏幕中频斑驳直降 **`5.06×`**、对比度保留 `99.39%`；`IC1848 OIII` 降 **`2.97×`**；`NGC7380 OIII` 降 **`1.96×`**；以及 `NGC2244 OIII/SII`、`M16 Ha`）：

![ASI294MM Pro 6 目标弱信号实测](docs/images/session_294mmpro_6targets_autostretch_proof.png)

---

## 五、快速安装与使用指南（Windows CUDA & macOS Apple Silicon M1–M4）

### 5.1 克隆仓库（最新线性 `FieldNet` 去星与 `NarrowbandNet` 降噪权重已随仓内置，开箱即用！）

```bash
git clone https://github.com/Distagon-T/SC_Astra.git
cd SC_Astra
# 可选：额外下载 BlurX 与旧版 v4 权重至 models/
python download_weights.py
```

### 5.2 macOS Apple Silicon (`M1 / M2 / M3 / M4`) 一键部署

在安装 Siril 1.4.x 后，终端运行一键脚本即可自动配置 ARM64 `PyTorch MPS + CoreML + PyQt6`、链接 `sc_astro.pth`、实机验证 **`FieldNet` 与 `NarrowbandNet`** 的 M 芯片加速推理，并向 Siril 菜单注册唯一的 **`SC_Astro_Studio.py`**：

```bash
chmod +x install_mac_m_series.sh
bash install_mac_m_series.sh
```

### 5.3 Windows (NVIDIA CUDA / DirectML / CPU) 部署

```powershell
& "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" -m pip install numpy scipy astropy PyQt6 onnxruntime
& "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
& "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" install_to_siril.py
# 可选：同时下载 BlurX 与旧版 v4 权重
& "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" download_weights.py
```

### 5.4 单入口使用与中英双语切换

1. **Siril 1.4 交互式 GUI（推荐唯一入口）**：打开 Siril 1.4 → 顶部菜单 **`脚本 (Scripts)`** → 点击 **`SC_Astro_Studio`**。打开后顶部集成 **`BlurX` / `StarX` / `NoiseX` / `流水线` / `批量处理`** 全部功能，右上角点击 **`🌐 EN` / `🌐 中文`** 即可实时切换语言。
2. **批量后缀路由模式（GUI `▤ 批量处理` 标签页 & `--batch-dir` 命令行）**：
   ```bash
   python siril_plugins/SC_Astro_Studio.py --batch-dir ./masters --output-dir ./processed --by-suffix
   ```
3. **脱离 Siril 独立桌面 GUI & 单工具命令行（`--tool blurx|starx|noisex`）**：
   ```bash
   python siril_plugins/SC_Astro_Studio.py --gui --lang zh --input your_stack.fit
   python siril_plugins/SC_Astro_Studio.py --tool noisex --input OIII_starless.fit --output OIII_clean.fit --filter-override OIII --denoise 0.90 --detail 0.23
   ```

---

## 六、使用您自己的 FITS 素材继续微调与复现训练（支持 CUDA 与 Apple Silicon MPS）

```bash
python -m training.train_narrowband --steps 12000 --batch 10 --size 224 --output models/narrowband_custom.pt
python -m training.train_field_joint --steps 15000 --output models/field_joint_custom.pt
python -m unittest discover -s tests -v
```

---

## 开源许可与致敬

本项目基于 **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）协议发布。

**特别致敬 [RC Astro](https://www.rc-astro.com/)**：诚挚致敬 Russell Croman 与 RC Astro 团队，正是其开创性的 `BlurXTerminator`、`StarXTerminator` 与 `NoiseXTerminator` 启发了本项目在 Siril 开源生态中的探索与实现。**SC Astro** 为完全独立的开源项目，与商业软件 RC Astro 无隶属或背书关系，全部源码与模型权重均由本地硬件基于公开与实拍数据独立训练获得。同时感谢 Siril 团队（`sirilpy`）、Astropy、NASA MAST (HST/JWST)、ESA Gaia DR3、NAFNet、WiSE-FT 与广大天文摄影同好社区的开源贡献。
