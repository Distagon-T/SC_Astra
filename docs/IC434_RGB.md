# IC 434 的 RGB 降噪、去星与线性回叠

先看 [缩星回叠全图](QC/RGB_recombined.png) 和 [参宿二原尺寸对照](QC/Alnilam_1to1.png)。PNG 仅供观察，继续处理请用 32 位浮点 FITS。原始输入和上一次导出均保留。

## 在 Siril 中使用

| 文件 | 用途 |
| --- | --- |
| `RGB_recombined.fit` | 已缩星回叠，适合直接查看和继续拉伸 |
| `RGB_starless.fit` | 单独处理星云的线性底图 |
| `RGB_stars_reduced.fit` | 经过缩星和外翼衰减的彩色星点层 |
| `RGB_stars.fit` | 完整星点和散射光层，适合自己调整 |
| `RGB_denoised.fit` | 保留完整星层的降噪版 |

在 Pixel Math 中分别加载底图和两份星层，给它们取名 `N`、`S`、`R`，分别表示无星、完整星、缩小星。在线性状态下相加。保持原始标度，关闭额外的归一化和重缩放。

- `N + R` 还原本次推荐回叠版。
- `N + S` 还原带星降噪版。
- `N + 0.75*R + 0.25*S` 可略微放大星点，也会加回一部分光晕。

星点层单独自动拉伸时背景非常接近零。建议在合成图上检查星点大小。已非线性拉伸的图层不再满足这里的等式。原始全幅 RGB 为 8121 × 5392，未混入 Ha 或 SII。

## 质检

- [Siril 联动自动拉伸，三列原尺寸对照](QC/Siril_1to1.png) 使用本机 Siril 1.4.6 的 `autostretch -linked`，每幅图各算一次。暗部饱和度会随直方图变化。另有[独立通道预览](QC/RGB_starless_unlinked.png)。
- [固定拉伸的旧版和新版无星图](QC/Starless_fixed_1to1.png) 与 [原始、降噪、缩星回叠](QC/RGB_fixed_1to1.png) 均使用同一组显示参数。所有局部图按原图像素裁切。查看器应设为 100%。
- [窄带对照](QC/Narrowband_1to1.png) 保持每份原片方向。Ha 和 SII 方向不同，各自为 8288 × 5644。混合前要配准和裁切。OIII 来自另一个天体，仅供测试。
- 17 份 FITS 从交付目录回读，CHECKSUM、DATASUM、尺寸、位深、有限值及原片已有的 WCS 坐标字段均通过核对。完整星层和缩星层各自与无星图做 float32 加法时，全幅相对相应交付图的最大绝对像素误差均为 0。该结果只验证图层算术，不代表物理分离准确率。

### 本图的实测结果

| 指标 | 结果 |
| --- | --- |
| 参宿二中心与周围的 B−R 中位数之差 | 上次 3.99 × 10⁻⁶，本次 1.69 × 10⁻⁷。取中心半径 190 像素和 300–400 像素环带。局部色差下降也受核心重建影响 |
| 106 颗孤立星的绿色通道等效半高宽中位数 | 完整星层 2.36 px，缩星层 2.14 px，约缩小 9.4%。从半峰值以上面积换算等直径圆，使用 8 倍插值 |
| 线性背景相邻像素绝对差中位数，按 R、G、B 排列 | 原始 5.49、3.25、3.52，上次降噪 0.87、0.79、0.79，本次 0.14、0.12、0.10，均以 10⁻⁵ 为单位 |

背景测量在 6 个 450 × 450 的取样框内剔除恒星，再对每框水平相邻像素的绝对差取中位数，最后汇总各框中位数。这个指标只描述单像素尺度的起伏。它不能衡量真实信噪比，也不能证明暗尘纹理都得到保留。详见 [QC/ic_report.json](QC/ic_report.json)。

## 算法与适用范围

旧版 RGB 权重的 60 个张量与项目内 StarNet 的 `weights_G_RGB.h5` 对应张量完全相同。项目已有的 600 步训练报告记录的是单通道主干。旧版后处理按星核面积设置 195–390 px 的处理半径，用周围低频背景与单尺度噪声大范围混合。强拉伸下容易出现圆盘。旧版脚本的局部展示还对裁切做了缩放。

本次新增独立的 IC 434 处理入口，未替换 Siril 插件的默认模型。用项目已有星云样本和本图实测的星点、相关噪声构造训练对。第一阶段 6,000 步，第二阶段 8,000 步，从第二阶段选择第 7,750 步权重。1,275 个天空块用于训练，154 个用于留出验证。该验证只用于模型选择，不能代替真实无星参考图。亮区散粒噪声采用既有通道斜率的近似模拟，未从焦比和总时长推算电子计数。

以线性数据测量宽翼，再按方位校正偏心残余。八方向网络推理联合估计三色弥散信号，按可用样本回填细节。缩星在共享 RGB 亮度上算衰减系数，减弱宽翼，同时压缩恒星核心。实际分离受到原片饱和、配准、背景梯度、SCNR 和前期处理的影响。参宿一附近仍较柔和。饱和星下方无法直接观测，采用周边亮度估计及匹配噪声，局部纹理不应当作新发现的星云细节。原始 FITS 应保留用于测光。

## 窄带

`Mono` 下是本地 `Ha.fit`、`SII.fit` 的带星降噪、无星、完整星层和回叠图。使用已有 NoiseX NB v1 和 StarX NB v2，另做亮核保护与小范围修复。两幅原图各有一个边缘零像素，保持为零。局部暗背景的相邻差中位数分别从 1.08 × 10⁻⁴ 降到 1.97 × 10⁻⁵、从 9.90 × 10⁻⁵ 降到 1.47 × 10⁻⁵。个别强星附近仍有淡残影。

未在本次 IC 434 目录找到 OIII。`OIII_NGC6888_test` 处理了项目自带的 1024 × 1024 NGC 6888 样本。相对项目配套参考图，带星图平均绝对误差从 9.77 × 10⁻⁴ 降到 6.76 × 10⁻⁴，无星图从 1.14 × 10⁻³ 降到 3.61 × 10⁻⁴。不能把这一组结果当作马头星云 OIII 实测。

## 从项目根目录复跑

使用装有 PyTorch、NumPy、SciPy 和 Astropy 的环境，训练使用 CUDA。下列路径以本机数据为例，输出选新的目录。RGB 标定表和模型针对这幅构图和采样率，不能直接套到其他构图或分辨率。

```powershell
python -m sc_astro_siril.ic434 E:/IC434-tmp/RGB_composed.fit .tmp/repeat_rgb
python -m sc_astro_siril.ic434_mono E:/IC434-tmp/Ha.fit Ha .tmp/repeat_mono
python -m sc_astro_siril.ic434_mono E:/IC434-tmp/SII.fit SII .tmp/repeat_mono
python -m training.train_field_rgb E:/IC434-tmp/RGB_composed.fit --output .tmp/base_ic434.pt
python -m training.train_field_rgb E:/IC434-tmp/RGB_composed.fit --initialize .tmp/base_ic434.pt --output .tmp/detail_ic434.pt
```

本机推理权重位于 `models/field_rgb_ic434_detail.pt`，SHA-256 为 `46cde09c450515dce2cd9b7ae6483a0621eba7815ae535f3e07b4dc8af671b3c`。交付目录附有一份权重备份。复跑可通过 `--weights` 指定该路径。

## 调研参考

[RC Astro 对线性去星与回叠的说明](https://www.rc-astro.com/starxterminator-usage-notes/) 和 [StarXTerminator 对大星与噪声匹配的说明](https://www.rc-astro.com/starxterminator-version-2-ai-11-release-notes/) 用作工作流参考。另核对了 [StarNet 开源实现](https://github.com/nekitmm/starnet) 与 [Siril 自动拉伸参数](https://siril.readthedocs.io/en/stable/processing/stretching.html)。本次运行的是本地代码和模型，未调用 RC Astro 商业插件。

