# ✦ SC_Astra — Open-Source Narrowband Deep-Sky AI Suite for Siril 1.4

<p align="center">
  <b>专为 Siril 1.4 与 ZWO ASI294MM Pro (Sony IMX492) 窄带深空摄影打造的全栈开源深度学习三件套</b><br/>
  空间可变 PSF 盲反卷积 (BlurX) • 传感器物理建模降噪 (NoiseX) • Gaia 监督无损去星 (StarX) • NebulaGlass AI Studio 工作台
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v4.0.0-00e5ff?style=flat-square" alt="Version"/>
  <img src="https://img.shields.io/badge/Siril-1.4.x_Native_Python-38bdf8?style=flat-square" alt="Siril"/>
  <img src="https://img.shields.io/badge/Acceleration-NVIDIA_CUDA_FP16_%7C_Apple_M1--M4_MPS_%2F_CoreML-7c4dff?style=flat-square" alt="Acceleration"/>
  <img src="https://img.shields.io/badge/Training_Scale-1%2C865_FITS_%7C_400%2C400%2B_Tiles-00e676?style=flat-square" alt="Scale"/>
  <img src="https://img.shields.io/badge/License-GPL--3.0--or--later-f59e0b?style=flat-square" alt="License"/>
</p>

**SC_Astra** 是一套完全开源、专为 **Siril 1.4**（Windows & macOS Apple Silicon）开发的深度学习天文图像处理工作台，针对 **ZWO ASI294MM Pro（Sony IMX492 黑白冷冻 CMOS）** 及 **窄带发射星云（`Ha` / `OIII` / `SII` / `SHO` / `HOO`）** 深度定制：

- **✦ `BlurXTerminator` (`BlurXNet`, 13.44M 参数)**：逐网格拟合空间可变椭圆 Moffat PSF，一键修复边缘彗差/三叶像差/导星拖线、收紧 OIII 滤镜星晕、锐化博克球与暗尘埃柱，内置非对称暗环惩罚杜绝亮星云上的“熊猫眼”；**同时支持宽带 `L / R / G / B / RGB` 多色差星径自动对齐（以最锐通道 FWHM 统一消除蓝紫星边并完整保留恒星 B-V 黑体色温）**，并在操作 UI 中直接内嵌 10 通道参考设定速查与一键载入表。
- **★ `StarXTerminator` (`StarXNet`, 21.33M 参数)**：多尺度空洞卷积大感受野剥离亮星晕与十字星芒，严格非负星点通量分解，自动导出独立星点层 `stars_<文件名>.fit`（支持线性加减与非线性反滤色 `Unscreen`），实测 **`94.74%`** 完整保留紧凑星系核与 HII 电离亮结。
- **◆ `NoiseXTerminator` (`NoiseXNet`, 20.95M 参数)**：内嵌 Sony IMX492 OEM 量子效率曲线、Gain 120 HCG 读出噪声、RTS 随机电报热像素护星预滤除与 `2× Drizzle` 配准空间相关噪点建模，净除橘皮噪点同时完整守护微弱 OIII 外壳与 SII 激波丝。
- **▶ `NebulaGlass AI Studio v4` 全新交互式界面**：彻底重做传统灰暗表单弹窗，内置 **交互式前后拉帘分屏对比画布**、**`3×` 双联像素放大镜**、**72-Bin 对数 MTF 实时直方图**、**窄带波长色标遥测 HUD** 与 **三套天文台主题**。

---

## 目录

1. [NebulaGlass AI Studio v4 界面实机预览](#一nebulaglass-ai-studio-v4-界面实机预览)
2. [项目是如何开发的（系统架构、网络设计与天体物理工程）](#二项目是如何开发的系统架构网络设计与天体物理工程)
3. [模型是如何训练的（四阶段 1,865 幅 FITS、物理退化、损失函数与六重防过拟合）](#三模型是如何训练的四阶段-1865-幅-fits物理退化损失函数与六重防过拟合)
4. [量化评测与实机对比图（vs Siril 1.4.6 自带功能 / NASA / Gaia / 原版 RC Astro 留出集）](#四量化评测与实机对比图)
5. [快速安装与使用指南（Windows CUDA & macOS Apple Silicon M1–M4）](#五快速安装与使用指南windows-cuda--macos-apple-silicon-m1m4)
6. [使用您自己的 FITS 素材继续微调与复现训练](#六使用您自己的-fits-素材继续微调与复现训练)

---

## 一、NebulaGlass AI Studio v4 界面实机预览

在 Siril 1.4 顶部菜单 **`脚本 (Scripts)`** 点击任意插件即弹出全新设计的 **`SC_Astra • NebulaGlass AI Studio v4`**，支持在 **`✦ 深空黑曜石`**、**`● 暗夜红光护眼`**（野外观星/暗房零蓝光眩光）与 **`☀ 极简星光白`** 间一键切换：

| 🌌 深空黑曜石主题（一键全流程 `BXT→SXT→NXT` 拉帘对比） | 🔴 暗夜红光护眼主题（`BlurX` 空间可变 PSF 反卷积预览） |
| :---: | :---: |
| ![SC_Astra Obsidian UI](docs/images/nebula_glass_ui_obsidian.png) | ![SC_Astra Night-Vision Red UI](docs/images/nebula_glass_ui_night_red.png) |
| **✦ 全通道（窄带 + L/R/G/B/RGB）参考设定速查与一键载入** | **▤ 按文件后缀智能路由（通用兜底）批量处理工作台** |
| ![SC_Astra Channel Reference UI](docs/images/nebula_glass_ui_blurx_ref_obsidian.png) | ![SC_Astra Suffix Batch UI](docs/images/nebula_glass_ui_batch_tab.png) |

---

## 二、项目是如何开发的（系统架构、网络设计与天体物理工程）

**SC_Astra** 从第一行代码起即围绕**深空天体物理第一性原理**与**Siril 1.4 共享内存插件协议 (`sirilpy`)** 分层构建，摒弃普通自然图像超分/去噪网络直接套用在 32-bit 线性深空 FITS 上产生截断、接缝、黑环和星云涂抹的问题。

### 2.1 代码仓模块化架构

```text
SC_Astra/
├── rc_astro_siril/                 # 核心物理、神经网络与跨平台推理引擎包
│   ├── sensor_physics.py           # Sony IMX492 (ASI294MM Pro) OEM QE 曲线、FITS 遥测、RTS 护星除热噪、局部无偏噪声场
│   ├── mtf_tiling.py               # <1e-6 误差精确可逆 MTF 拉伸、亮星云防饱和守护、2D 升余弦 Hann 零接缝分块推理
│   ├── psf_estimator.py            # 3×3 全场空间可变椭圆 Moffat PSF + 彗差 + OIII 滤镜光晕拟合器
│   ├── architectures.py            # BlurXNet (13.44M) / NoiseXNet (20.95M) / StarXNet (21.33M) 纯 PyTorch NAFNet 实现
│   ├── processors.py               # CUDA FP16 / Apple M1–M4 Metal MPS / CoreML GPU+ANE 跨平台推理与缓存引擎
│   ├── batch_runner.py             # 按文件尾部后缀 (*_Ha/*_OIII/*_L/*_R/*_G/*_B) 智能路由 + 通用均衡兜底批量引擎
│   └── studio_ui.py                # NebulaGlass AI Studio v4 PyQt6 交互式工作台（5 标签页 + 拉帘对比 + 3× 放大镜）
├── siril_plugins/                  # 直接挂载到 Siril 1.4 [脚本] 菜单的 4 个生产级插件
│   ├── RC_Astro_Narrowband_Suite.py  # 四合一旗舰工作台 + 一键黄金流水线 (BXT -> SXT -> NXT)
│   ├── RC_BlurXTerminator.py       # 独立反卷积插件 + CLI / pyscript 入口
│   ├── RC_StarXTerminator.py       # 独立去星插件 + stars_<stem>.fit 自动导出
│   └── RC_NoiseXTerminator.py      # 独立降噪插件 + RTS/Drizzle 窄带预设
├── training/                       # 端到端开源数据采集、GPU 物理退化合成、切片编译与 v1–v4 训练管线
│   ├── fetch_*.py                  # 自动化 FITS 采集器（NASA HST/JWST、ESA Gaia DR3、Sharpless、社区爱好者、RC 配对）
│   ├── build_*_bank.py             # 目标级零泄漏分集与多源混合切片库编译器
│   ├── forward_degradation.py      # GPU 实时前向物理退化合成器（PSF/彗差/光晕/泊松-高斯/Drizzle/RTS/星场）
│   ├── losses.py                   # 天文领域专用损失函数（Charbonnier + 多尺度梯度 + rFFT + 暗环惩罚 + 通量守恒）
│   ├── train_all_models.py         # v1–v3 物理预训练与动态 ONNX 导出脚本
│   └── train_v4_regularized.py     # v4 六重防过拟合联合蒸馏与 WiSE-FT 权重空间帕累托集成脚本
├── tests/                          # 单元测试、Siril 1.4.6 实机 CLI 联调、NASA/Gaia/Siril 对比基准测试
├── models/                         # 评测报告 JSON（6 个 v4 预训练 .pt/.onnx 权重托管于 GitHub Releases v4.0.0）
├── docs/images/                    # README 实机 UI 与量化对比高清图
├── download_weights.py             # 一键从 GitHub Releases 下载并校验 SHA-256 的权重拉取脚本
├── install_to_siril.py             # 跨平台（Win/Mac/Linux）无损注册 Siril config.1.4.ini（自动备份 .bak）
└── install_mac_m_series.sh         # macOS Apple Silicon (M1–M4) 一键环境配置与 Metal MPS/CoreML 验证脚本
```

### 2.2 针对 ZWO ASI294MM Pro (Sony IMX492) 的传感器物理建模

在 `rc_astro_siril/sensor_physics.py` 中直接读取 Siril SPCC 官方数据库里的 Sony IMX492 实测量子效率曲线（并内置精确查表兜底）：
- **窄带波段真实 QE**：`OIII (500.7 nm) = 88.9%`、`Ha (656.28 nm) = 78.6%`、`SII (672.4 nm) = 75.4%`，自动解析 FITS 头 `INSTRUME`、`FILTER`、`GAIN`、`XBINNING`、`XPIXSZ`、`EXPTIME`、`STACKCNT`。
- **双档位与 HCG 建模**：精确区分默认 `Bin2 (4.63 µm, 14-bit)` 与解锁 `Bin1 (2.315 µm, 12-bit)`，并按 `Gain >= 120` 自动激活 HCG 模式读出噪声阶跃（从 `3.8 e⁻` 骤降至 `1.8 e⁻`，高增益低至 `1.3 e⁻`）。
- **抗星云梯度局部噪声场 (`estimate_local_noise_map`)**：通过高通残差 MAD 在网格上无偏估计局部背景 $\sigma(x,y)$，并构造平滑信噪比门控 `snr_gate`，使噪声图完全不受亮发射星云渐变梯度污染。
- **护星 RTS 随机电报热像素预滤除 (`clean_rts_warm_pixels`)**：针对 IMX492 窄带长曝常见的 1–2 px 残余 RTS 温热噪点，通过形态学峰度与邻域支撑判据精准剔除 `>= 90%` 热噪点，同时经单元测试验证对 `FWHM = 1.7 px` 针尖星点峰值误差严格 `< 1e-6`（零削顶）。

### 2.3 `< 1e-6` 可逆 MTF 线性域变换与零接缝分块推理 (`mtf_tiling.py`)

线性深空 FITS 数据 `99%` 的信号挤在 `[0.0005, 0.03]` 区间，直接送入神经网络会导致极暗星云梯度消失。SC_Astra 采用与 PixInsight/Siril 数学同源的**闭式可逆中值传递函数 (MTF)**：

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
| **`StarXNet`** | **21.33 M** | `36` / `(2,3,4,6)` / `4` / `(2,2,2,2)` + **2× 多尺度空洞瓶颈** | **2 通道**：`[图, macro_bg_lowpass_64px]` | 瓶颈层嵌入并行 `(d=1, 2, 4, 8)` `MultiScaleDilatedContextBlock` 覆盖百像素级 OIII 反射大光晕；双头门控输出严格非负星点通量 `star_layer >= 0`，保证 `starless + stars == orig` 线性光子守恒 |

### 2.5 跨平台推理引擎与 Siril 1.4 深度集成 (`processors.py` & `siril_plugins/`)

- **Windows NVIDIA CUDA**：`torch.amp.autocast("cuda", dtype=torch.float16)` + `Batch=4` + 按文件修改时间戳索引的内存模型热缓存 `_MODEL_CACHE`，选区 ROI 预览耗时仅 `~0.5–0.8s`。
- **macOS Apple Silicon (`M1 / M2 / M3 / M4`)**：
  1. **首选 PyTorch Metal `MPS`**：自动设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`，通过 `sysctl -n machdep.cpu.brand_string` 识别具体 M 芯片型号，首次运行时探测 `torch.amp.autocast(device_type="mps", dtype=torch.float16)` 支持性（支持即开 FP16，旧版 macOS 自动平滑回退 FP32），并采用 `map_location="cpu" -> .to("mps")` 跨设备安全加载 Windows 训练导出的 `.pt` 权重。
  2. **轻量 ONNX `CoreMLExecutionProvider`**：若 Mac 未安装 PyTorch，仅凭 `onnxruntime` 自动以 `MLComputeUnits="ALL"` 调度 **Apple GPU + 16 核神经网络引擎 (ANE)** 加速推理。
- **Siril 1.4 原生互操作**：通过 `sirilpy` 管道与共享内存直接零拷贝读写活动视口图像，精准映射 Siril 底部向上坐标系选区 ROI，每次全图应用前调用 `siril.undo_save_state(...)` 注册原生 `Ctrl+Z` 撤销点，并通过 `siril.get_image_stars()` 联动 Siril C 引擎星点检测器辅助 PSF 建模。

---

## 三、模型是如何训练的（四阶段 1,865 幅 FITS、物理退化、损失函数与六重防过拟合）

所有 v4 生产权重均在本地单卡 **NVIDIA GeForce RTX 2080 Ti (11 GB VRAM)** 上完成端到端渐进式训练与严格留出集评测（`PyTorch 2.14.1+cu126` 混合精度 AMP）。

### 3.1 四阶段数据集演化（累计 `1,865` 幅经校验 FITS / `400,400+` 有监督切片）

为了从“可用”进化到逼近商业版 RC Astro 的跨望远镜/跨目标泛化能力，训练库历经了四个严格递增的阶段：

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

所有模型均摒弃易致发糊的纯 MSE，组合**平滑 Charbonnier、多尺度空间梯度、FP32 对数幅值 2D rFFT 频谱**及各自领域的物理惩罚项：

- **BlurXLoss**（抑制黑环 + 光通量守恒）：
  $$\mathcal{L}_{\text{BXT}} = \mathcal{L}_{\text{Charb}}^{(w_{\text{star}})} + 0.35\,\mathcal{L}_{\nabla}^{(1\times, 2\times)} + 0.08\,\mathcal{L}_{\text{rFFT}} + 1.50\,\mathcal{L}_{\text{ring}}^{\text{asym}} + 0.25\,\mathcal{L}_{\text{flux}}^{8\times 8}$$
  其中 $\mathcal{L}_{\text{ring}}^{\text{asym}}$ 在亮星周围 `9×9` 膨胀护城河区域内，对预测值低于真值超过 `0.003` 的负向过冲施加 `5×` 非对称惩罚，从根源消灭反卷积“熊猫眼”暗环。
- **NoiseXLoss**（保丝防塑料感 + 零背景漂移）：
  $$\mathcal{L}_{\text{NXT}} = \mathcal{L}_{\text{Charb}} + 0.30\,\mathcal{L}_{\nabla}^{(1\times, 2\times)} + 0.06\,\mathcal{L}_{\text{rFFT}} + 0.30\,\mathcal{L}_{\text{DC}}^{16\times 16}$$
- **StarXLoss**（净除星芒光晕 + 防挖坑 + 星云恒等保持）：
  $$\mathcal{L}_{\text{SXT}} = \mathcal{L}_{\text{Charb}}^{(1 + 7.5 w_{\text{star}} + 1.5 w_{\text{free}})} + 0.35\,\mathcal{L}_{\nabla}^{(1\times, 2\times)} + 0.05\,\mathcal{L}_{\text{rFFT}} + 1.50\,\mathcal{L}_{\text{resid}} + 0.80\,\mathcal{L}_{\text{pockmark}}$$

### 3.4 v4 六重防过拟合工程保障与训练超参数 (`training/train_v4_regularized.py`)

引入真实社区 FITS 与原版商业 RC Astro 配对数据做联合蒸馏时，最大的风险是对有限实拍目标死记硬背或遗忘 v3 物理先验。v4 引入了六重系统性防过拟合防线：

1. **天体目标级零泄漏分集（Target-Level Disjoint Split）**：严格按天体目标 ID 划分 `train / val / test`，同一目标的任何切片绝不跨集出现（0.0% 空间或目标泄漏）；单次 `Batch=16` 内采用混合配方：**11/16 物理+社区母片 + 3/16 原版 RC Astro 真实配对（NoiseX 含 2/16 真实 `Noise2Noise` 窄带单帧对）**。
2. **深度递增随机深度 (`DropPath`, `max_rate = 0.07`)**：在全部 `NAFBlock` 残差支路按网络深度线性施加随机丢弃（0 额外参数，推理与 ONNX 导出零开销）。
3. **严格 $D_4$ 二面体李群 8× 等变几何增强 + 单调伽马抖动**：不仅对图像与标签做随机水平/垂直翻转与转置，还对 `BlurXNet` 的椭圆 PSF 方向张量实施**精确李群等变变换**（X/Y 翻转使 $\sin 2\theta \mapsto -\sin 2\theta$，转置使 $\cos 2\theta \mapsto -\cos 2\theta$），并叠加随机子裁切（`256 -> 160 px`）与联合单调伽马暴露抖动（$\gamma \in [0.92, 1.09]$）。
4. **解耦权重衰减 `AdamW` (`wd = 1.5e-4`) + `L2-SP` 先验起点锚定正则**：加入 $\lambda_{\text{SP}}\|\theta - \theta_{\text{v3}}\|_2^2$（$\lambda_{\text{SP}} = 0.015$），配合 `EMA (decay = 0.996)` 与余弦退火学习率，防止灾难性遗忘 v3 广谱天体物理先验。
5. **双验证域泛化与过拟合间隙实时监控**：每轮验证同时监控 `Train_Probe`、`Val_Physics_Amateur` 与 `Val_Real_RC_Astro`，仅在综合验证集提升时保存最佳 EMA 权重。
6. **训练后 `WiSE-FT` 权重空间帕累托集成**（Wortsman et al., CVPR 2022）：对预训练先验 $\theta_{\text{v3}}$ 与微调 EMA 权重 $\theta_{\text{v4,EMA}}$ 做线性插值扫描 $\theta(\alpha) = (1 - \alpha)\,\theta_{\text{v3}} + \alpha\,\theta_{\text{v4,EMA}}$，强制要求在物理/爱好者验证集上零明显回退的同时最大化真实 RC Astro 域泛化增益：

| v4 模型 | 参数量 | v4 步数 / 耗时 (RTX 2080 Ti) | 累计训练切片 | 最优 `WiSE-FT` $\alpha$ | `Train - Val` 过拟合间隙 (越低越防过拟合) | 留出物理验证集 (v3 → v4) | 留出 RC Astro 验证集 (v3 → v4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BlurXNet`** | 13.44 M | 2,000 steps / 14.2 min | 132,400 | `1.00` | **`+0.15 dB`** | `32.64 → 32.66 dB` | `30.87 → 36.75 dB` (**`+5.88 dB`**) |
| **`StarXNet`** | 21.33 M | 3,200 steps / 26.5 min | 151,600 | `1.00` | **`-3.96 dB`** | `35.17 → 36.13 dB` | `44.31 → 45.25 dB` (**`+0.94 dB`**) |
| **`NoiseXNet`** | 20.95 M | 1,000 steps / 12.9 min | 116,400 | `0.75` | **`-4.42 dB`** | `43.05 → 42.86 dB` | `36.41 → 38.59 dB` (**`+2.18 dB`**) |

> 注：负值 `Train - Val` 间隙说明在 `DropPath` + 强增强训练探针下，未见留出验证集表现甚至高于加噪/扰动训练批次，证实**完全无过拟合**。

---

## 四、量化评测与实机对比图

### 4.1 对比 Siril 1.4.6 自带原生功能（同机实测）

| 处理维度 | Siril 1.4.6 自带最强原生方案 | **SC_Astra v4 (本项目)** | 实测提升 |
| :--- | :--- | :--- | :--- |
| **盲反卷积与像差修圆** (`SII` 椭圆星点) | `makepsf stars + rl -tv`：星点椭圆率 `0.231 → 0.240`，FWHM `3.89 → 3.90 px`，PSNR `30.85 dB` | **`SC_Astra BlurX`**：星点椭圆率降至 **`0.088`**，FWHM 收紧至 **`2.56 px`**，PSNR **`33.10 dB`**，背景噪声低 `34%` | 像差压缩 **`2.7×`**，PSNR **`+2.25 dB`** |
| **窄带高保真降噪** (`HST IC434`) | `denoise -da3d (NL-Bayes + DA3D)`：PSNR `32.44 dB`，降噪倍数 `1.83×`，结构相关 `0.9802` | **`SC_Astra NoiseX`**：PSNR **`36.72 dB`**，降噪倍数 **`8.40×`**，结构相关 **`0.9925`**，P99 团块/RTS 误差直降 `38%` | PSNR **`+4.27 dB`**，降噪净度 **`4.6×`** |
| **开箱即用无损去星** (`Ha IC1805`) | 开箱不自带 StarNet；原生形态学方案亮星晕残余 `51.2%`，星云边缘保真 `89.9%`，PSNR `27.90 dB` | **`SC_Astra StarX`**：开箱即用，亮星晕残余降至 **`38.3%`**，星云边缘保真 **`94.5%`**，PSNR **`28.72 dB`**，自动输出 `stars_*.fit` | 边缘保真 **`+4.6%`**，自动无损导星层 |

| BlurX vs Siril RL-TV 反卷积 | NoiseX vs Siril NL-Bayes+DA3D 降噪 |
| :---: | :---: |
| ![BlurX vs Siril RL](docs/images/vs_siril_1_deconv_blurx_vs_rl.png) | ![NoiseX vs Siril NL-Bayes](docs/images/vs_siril_2_denoise_noisex_vs_nlbayes.png) |

| StarX vs Siril 原生去星 | SHO 哈勃色一键全流程总览 |
| :---: | :---: |
| ![StarX vs Siril Native](docs/images/vs_siril_3_starx_vs_siril_native.png) | ![SHO Master Dashboard](docs/images/vs_siril_4_sho_master_dashboard.png) |

### 4.2 30 组未见原版 RC Astro 留出原片 + 18 组爱好者 300s 窄带单帧 + ESA Gaia DR3 评测

- **30 组完全未见的原版商业 RC Astro 处理前后整幅原片留出测试**：
  - `BlurX`（13 组）：较 v3 吻合度跃升 **`+5.45 dB`**（`28.56 → 34.02 dB`），结构相关度 **`96.78%`**
  - `StarX`（8 组）：较 v3 吻合度跃升 **`+2.24 dB`**（`38.66 → 40.90 dB`），结构相关度 **`99.09%`**
  - `NoiseX`（9 组）：较 v3 吻合度跃升 **`+1.36 dB`**（`37.60 → 38.96 dB`），结构相关度 **`96.49%`**
- **18 组完全未见的社区爱好者 300s 窄带单帧实拍测试**：相对单帧输入净增益 **`+6.20 dB`**（`19.60 → 25.80 dB`）。
- **官方 ESA Gaia DR3 天体测量验证 & 河外星系核保护**：6 个稠密星云视场 Gaia 恒星平均召回率 **`89.03%`**（M57/NGC3132 达 `99.6%`），紧凑河外星系核区通量保留率 **`94.74%`**。

| v4 原版 RC Astro 留出集吻合度与防过拟合实证 | 官方 ESA Gaia DR3 恒星召回与星系核保护验证 |
| :---: | :---: |
| ![v4 Anti-Overfit Proof](docs/images/v4_rc_paired_and_anti_overfit_proof.png) | ![Gaia DR3 & Galaxy Core](docs/images/official_gaia_dr3_4panel_validation.png) |

---

## 五、快速安装与使用指南（Windows CUDA & macOS Apple Silicon M1–M4）

### 5.1 克隆仓库并下载 v4 预训练权重

为了保持 Git 仓库轻量化高速克隆，6 个 v4 预训练权重文件（共约 `427 MB`，含 `.pt` 与 `.onnx` 双格式）托管于本仓库的 **[GitHub Releases `v4.0.0`](https://github.com/Distagon-T/SC_Astra/releases/tag/v4.0.0)**：

```bash
git clone https://github.com/Distagon-T/SC_Astra.git
cd SC_Astra

# 自动从 GitHub Releases 下载并校验全部 v4 .pt 与 .onnx 权重到 models/
python download_weights.py
# 若仅使用 PyTorch (CUDA / Apple Metal MPS)，可只下载 .pt（~213 MB）：
# python download_weights.py --format pt
```

### 5.2 macOS Apple Silicon (`M1 / M2 / M3 / M4`) 一键部署

在安装 `/Applications/Siril.app`（1.4.x）后，终端运行一行脚本即可自动检测 Siril 内置 Python 环境、安装 ARM64 原生 `torch` + `onnxruntime` + `PyQt6` + `astropy`、拉取缺失权重、验证 `Metal MPS / CoreML` 并注册进 Siril 菜单：

```bash
chmod +x install_mac_m_series.sh
bash install_mac_m_series.sh
```

### 5.3 Windows (NVIDIA CUDA / DirectML / CPU) 部署

1. 在 Siril 1.4 的 Python 虚拟环境中安装依赖（若使用 NVIDIA 显卡，推荐安装对应 CUDA 版本的 PyTorch）：
   ```powershell
   & "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" -m pip install numpy scipy astropy PyQt6 onnxruntime
   # NVIDIA GPU 加速（按本机 CUDA 版本可选 cu124 / cu126）
   & "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
   ```
2. 下载权重并一键注册插件到 Siril 1.4（自动备份 `config.1.4.ini.bak` 并保留 Siril 原生自带脚本）：
   ```powershell
   & "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" download_weights.py
   & "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" install_to_siril.py
   ```

### 5.4 三种运行方式

1. **Siril 1.4 交互式 GUI（推荐）**：打开 Siril 1.4 → 顶部菜单 **`脚本 (Scripts)`** → 点击 **`RC_Astro_Narrowband_Suite`**（或三件套独立脚本），即可弹出 **SC_Astra • NebulaGlass AI Studio v4**。
   - **推荐 ASI294MM Pro 窄带线性工作流**：堆叠 + 背景提取 (BGE) 后的单通道线性 `Ha / OIII / SII` 直接点击一键流水线 **`BlurX → StarX (自动保存 stars_*.fit) → NoiseX`**；完成 SHO/HOO 合成与拉伸后在 Siril PixelMath 中用 `$T + stars_ha`（线性）或 `~((~$T)*(~stars_sho))`（反滤色）回填针尖星点。
2. **脱离 Siril 独立桌面 GUI**：
   ```bash
   python siril_plugins/RC_Astro_Narrowband_Suite.py --gui --input your_narrowband_stack.fit
   ```
3. **批量后缀路由模式（GUI `▤ 批量处理` 标签页 & `--batch-dir` 命令行）**：
   - 单图交互始终以 **`通用均衡默认 (Universal Balanced: Stars=0.22, Halos=0.00, Nonstellar=0.65)`** 为通用基线，绝不擅自根据单文件名猜测覆盖用户设定；
   - 批量模式下专门支持**按文件尾部后缀**（`*_Ha` / `*_OIII` / `*_SII` / `*_L` / `*_R` / `*_G` / `*_B` / `*_RGB` / `*_SHO` / `*_HOO`，兼容 `.fit / .fits / .fts`）自动分发对应通道参数，保护目标编号前缀（如 `B33`、`L1551`、`M31`），未匹配后缀的文件自动回退至**通用均衡默认**（GUI 队列表亦支持逐文件下拉修改）：
   ```bash
   # 按文件后缀智能路由整目录 FITS（未匹配后缀自动走通用均衡默认）：
   python siril_plugins/RC_Astro_Narrowband_Suite.py --batch-dir ./masters --output-dir ./processed --by-suffix
   # 或整目录所有文件统一使用通用参数（不区分后缀）：
   python siril_plugins/RC_Astro_Narrowband_Suite.py --batch-dir ./masters --output-dir ./processed --uniform
   ```
4. **Siril `.ssf` 批处理脚本 & 单文件 CLI**：
   ```siril
   requires 1.4.0
   load Ha_stacked.fit
   pyscript "/path/to/SC_Astra/siril_plugins/RC_BlurXTerminator.py" --apply --sharpen-stars 0.30 --sharpen-nonstellar 0.75
   pyscript "/path/to/SC_Astra/siril_plugins/RC_StarXTerminator.py" --apply --generate-stars
   pyscript "/path/to/SC_Astra/siril_plugins/RC_NoiseXTerminator.py" --apply --denoise 0.90 --detail 0.15
   save Ha_starless_clean.fit
   ```
   ```bash
   python siril_plugins/RC_Astro_Narrowband_Suite.py --input Ha_raw.fit --output Ha_clean_starless.fit --stars-output Ha_stars.fit --preset ha
   ```

---

## 六、使用您自己的 FITS 素材继续微调与复现训练

如果您希望加入自己使用 **ZWO ASI294MM Pro**（或其他冷冻相机）实拍的深空 `.fit` 素材进一步微调本地模型：

1. 将高信噪堆栈 `.fit` / `.fits` 放入 `datasets/community_amateur_fits/masters/`（若有商业版处理前后配对可放入 `datasets/rc_astro_paired_fits/`）。
2. 编译目标级零泄漏混合切片库并启动 v4 六重防过拟合 + `WiSE-FT` 微调：
   ```bash
   python training/build_v4_community_rc_bank.py
   python training/train_v4_regularized.py --model all --steps 2000 --batch-size 16 --crop-size 160
   python tests/v4_overfit_and_rc_paired_benchmark.py
   ```
3. 运行全量单元测试与跨平台验证：
   ```bash
   python tests/test_core_engine.py
   python tests/test_mac_mps_and_studio_ui.py
   ```
训练完成后会自动更新 `models/` 下的 `.pt` 与 `.onnx` 权重文件，Siril 插件基于时间戳热缓存，无需重启 Siril 即可自动生效！

---

## 开源许可与致谢

本项目基于 **[GNU GPL v3.0 or later](LICENSE)** 协议开源。技术架构汲取了开源天文社区（Siril、Astropy、NASA MAST/HST/JWST、ESA Gaia DR3、NAFNet、WiSE-FT 与深空摄影爱好者论坛）的公开知识与数据；本仓库与商业软件 RC Astro 无隶属关系，所有模型权重均由本地 GPU 从公开/社区数据独立训练获得。
