# Siril 中的 FieldNet 线性降噪、去星与缩星回叠

适用输入为已配准、叠加的线性 RGB，或单通道 Ha、SII、OIII。可直接使用 Siril 的 AutoStretch 查看，屏幕拉伸不会写入 FITS。建议先完成通道配准、裁边与背景校准。已做永久拉伸的图像可选择原有的 Unscreen 路径。

## 单独处理和流水线处理

在 Siril 的脚本菜单中，`RC_StarXTerminator.py` 打开去星页，`RC_NoiseXTerminator.py` 打开降噪页，`RC_BlurXTerminator.py` 打开反卷积页。这三个脚本共用同一个工作台。可以从任一入口切换到 **流水线**，也可以用 `RC_Astro_Narrowband_Suite.py` 直接打开流水线。

1. 先在 Siril 中打开图像，选一个同时包含亮星、暗背景和星云边缘的区域。打开项目中的 StarX 插件或工作台，切换到 **StarX**。
2. 只去星时使用 **StarX**，关闭回叠。只降噪时使用 **NoiseX**，可以直接载入已有的无星图。需要连续处理时进入 **流水线**，取消 BlurX，勾选 StarX 和 NoiseX。先在各自的页面配置参数。
3. 运行预览。未选区域时使用中央选区。左右拖动分隔线比较原图和处理结果，两边使用同一组根据原图计算的显示拉伸参数。
4. 流水线勾选 **最后缩星回叠**，或在 StarX 单步操作时勾选 **预览和应用缩星回叠图**，拖动 **缩星强度**。滑块复用缓存的星云层、星点层与缩星系数。取消勾选即可切回无星图。改变降噪、光晕或其他推理参数后需重新预览。
5. 点击 **应用** 提交当前选择的版本。回叠开关同时决定预览和最终输出。勾选 **生成并自动保存独立星点 FITS 文件** 时，始终导出未经缩星的星点层。请给不同试验选择不同文件名，避免覆盖已有的同名星点文件。

| 设置 | 结果 |
| --- | --- |
| 回叠关闭 | 无星图 |
| 回叠开启，强度 0 | 完整星点加回当前的无星图 |
| 强度 0.35–0.55 | 轻度减弱星翼 |
| 强度 0.65 | 滑块默认值，建议先从这里观察星场和星云的平衡 |
| 强度 1 | 最大收缩，仍保留星核 |

缩星系数由星点层的局部亮度分布计算。RGB 三通道使用相同的非负系数，回叠不会从当前无星图中扣减亮度。滑块表示原星点和最强收缩之间的插值比例，0.75 不代表星径缩小 75%。在线性浮点模式下，原始星点层与**降噪前**无星图相加还原输入。已经回叠的图不要再次添加星点层。

**单图流水线和批处理**各有模块复选框。StarX 先分离并暂存完整星点层，NoiseX 独立估计无星图的噪声并处理，最后按需回叠。关闭星点文件导出也可以在同一流水线回叠。Siril 单图模式为去星、降噪和最后回叠分别保存撤销点。批处理按文件后缀路由时保留各通道预设。

## 处理原理与适用范围

- 从每个通道的局部差分和背景统计估计噪声尺度，用亮区的低分位方差估计随信号增加的额外方差。无有效拟合时额外项为零。该估计包含叠加和重采样的影响，无法代替实测的相机增益或光子计数。
- FieldNet 对三色联合输入和单通道复制输入分别训练，输出三路星云估计和一路共用星点信号。推理使用带边缘上下文的分块，开启大重叠时增加第二个方向的推理。单色结果只写一层。
- 两个模块共用已训练的权重，分别推理。NoiseX 不调用去星、光晕拟合或星点分离。StarX 不调用降噪器，导出的星点层不随 NoiseX 参数改变。
- 亮星外晕通过多方向采样估计。重叠的星翼以较强的分量为准，减少重复扣除。围绕强饱和星，按周围亮度梯度延拓低频背景，按尺度混合多个方向取样的周边纹理。算法不使用目标名称、视场坐标或特定焦比。饱和星核和被强光遮挡的区域为估计值，不能用于测光。
- 平场和叠加可能改变饱和值。宽星核低于标称白点时，额外检查平顶形状和向外下降的速度，减少把弥散星云误识别为亮星的情况。在单通道图上，估计宽反射晕的方位变化，并参考邻近背景检查星翼处的亮度下降。校正暗圈时只从已有星点层中返还过量扣除的信号。背景起伏明显时会限制校正力度。
- 反射星云、密集双星、严重偏心反射和衍射星芒可能有残余。检查这些区域时可以降低光晕抑制，比较缩星回叠前后。选区边缘的上下文、极大光晕或同时使用 BlurX 都可能导致局部预览与整图略有差异。
- 能处理二维单色及通道优先或最后的三色输入。插件沿用非负强度约定，支持归一化浮点、16 位无符号及以 ADU 保存的浮点图。负值会裁到零。用于视觉后期处理，测光和定量分析请保留原始线性积分图。

## 命令行和模型

在 Siril 脚本中使用已注册的插件，可将脚本名替换为完整路径。

```text
pyscript RC_StarXTerminator.py --apply --generate-stars
pyscript RC_NoiseXTerminator.py --apply --denoise 0.91 --detail 0.20
```

通过套件指定参数时，可用下面的命令。

```text
pyscript RC_Astro_Narrowband_Suite.py --apply --steps sxt,nxt --denoise 0.88 --detail 0.24 --chroma-denoise 0.85 --recombine --shrink-strength 0.75 --generate-stars
```

不加 `--recombine` 时输出无星图。只设置 `--shrink-strength` 不会自动切换主图类型。Python 调用保留原有处理器默认设置，通用模型需显式传入 `adaptive=True`。

```python
from dataclasses import replace
from rc_astro_siril import NoiseXParams, StarXParams, run_starx, run_noisex, recompose_image

noise = NoiseXParams(adaptive=True, denoise=.88, detail=.24, chroma_denoise=.85)
params = StarXParams(adaptive=True, generate_stars=True)
sky, stars, info = run_starx(image, params)
clean, info = run_noisex(sky, noise)
recombined, info = recompose_image(clean, stars, replace(params, recombine=True, shrink_strength=.75))
```

模型随项目放在 `rc_astro_siril/weights/field_joint.pt` 和 `field_joint.onnx`。运行时优先 PyTorch，也支持 ONNX Runtime。早期型号和针对 IC434 的独立脚本仍可使用。新模型的训练入口为 `python -m training.train_field_joint --output models/field_joint_new.pt`，使用已有 `datasets/starless_v5/starless_v5_clean_bank.npz` 中分开的训练和验证纹理，叠加随机 Moffat 星点、不同欠采样程度、通道色差、插值噪声和信号相关噪声。本次训练为 15,000 步，未使用指定马头星云图作为训练输入。验证集损失只用于选择模型，不能直接解释为实拍信噪比。
