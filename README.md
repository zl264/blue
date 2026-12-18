# 浮点 RGB 视频保存

本机在项目目录直接使用 `.venv\Scripts\python.exe`。其他机器可在现有 Python 环境中运行 `python -m pip install -r requirements.txt`。只在使用张量时需要 PyTorch，沿用原环境的 PyTorch 与 torch_npu 组合。FFmpeg 默认使用 imageio-ffmpeg 提供的版本。如平台没有内置可执行文件，通过环境变量 `IMAGEIO_FFMPEG_EXE` 指定包含 libx264 和 10 位 libx265 的 FFmpeg。

## Python 调用

```python
from save_video import save_video

# 两个示例分别使用符合相应色彩规范的输入
print(save_video(sdr_rgb, "sdr.mp4", mode="sdr", fps=30))
print(save_video(hdr_pq_rgb, "hdr.mp4", mode="pq", fps="24000/1001",
                 value_range=(-1, 1)))
```

- 支持 NumPy 数组和 PyTorch Tensor，形状为 [T,H,W,3] 或 [T,3,H,W]。宽高为偶数。模型返回 [B,C,T,H,W] 时可先用 `frames = video[0].transpose(0,1)`。优先连续 FP16 或 FP32。默认有限浮点值在 [0,1]，超出指定范围会裁剪。不要传 BGR、线性光、绝对亮度或尚未做颜色变换的模型潜变量。
- `sdr` 要求 BT.709 非线性 RGB，由 ImageIO 写 H.264 8 位。传给 ImageIO 的二维数组是紧凑 YUV 缓冲区，输入参数中的尺寸和像素格式必须保留。关闭自动按 16 对齐缩放。
- `pq` 和 `hlg` 分别要求 BT.2020 PQ 和 BT.2020 HLG 的非线性 RGB。FFmpeg 直接写 HEVC Main 10，使用 hvc1 标识。播放端需要 HEVC 10 位解码支持，正确显示 HDR 还需要对应显示设备。未添加未知的母版显示参数、MaxCLL 或动态元数据。
- 全部输出均为恒定帧率、无音频 MP4，4:2:0、有限范围、中心色度采样。默认 `quality=14` 即 CRF 14。数字越小通常越清晰，文件也越大。输出为有损压缩，细小高饱和文字和噪点可能改变。函数等编码器完成并检查视频样本数后原子替换目标文件。已有同名文件会被替换。
- 从磁盘读取 .npy 可用 `python save_video.py frames.npy output.mp4 --mode pq --fps 30`。[-1,1] 输入增加 `--signed`。首次使用每个布局、精度、色彩组合有 Numba 编译或加载成本。建议在常驻进程内预热相同布局和精度的数帧，复用进程。

## 44 核与 4 张 910B3

使用设备张量时按最多 4 帧一批转到主机，BF16 直接读取原始位，在像素计算时扩展到 FP32。设备同步和传输算入函数耗时。该版本使用 CPU 编码，不调用昇腾视频硬编接口。本机未连接昇腾设备。

单路先使用默认设置。如四个推理进程各保存不同的视频，每进程可先试 `save_video(frames, path, mode="pq", workers=3, threads=6)`。前者控制像素转换并行数，后者控制编码线程或 x265 工作池大小。编码器还有辅助线程，多个进程务必使用不同输出路径。以实际素材为准，可按总吞吐和单路延迟再调。

## 第二版对照

第二版保持相同接口和编码设置，优化了向量化像素计算、BF16 和转置视图。常见的 permute 或 transpose 输出可以直接传入，无需预先调用 float 或 contiguous。NumPy 仍接收浮点数组，BF16 输入使用 PyTorch。

预热后，两版交替各跑三次，取完整保存时间的中位数。BF16 使用 CPU 上连续的 [C,T,H,W] 张量转置为 [T,C,H,W]。1080p 61 帧 SDR 从 0.538 秒降至 0.285 秒，PQ 从 1.464 秒降至 1.056 秒。FP32 1440p 210 帧 SDR 从 1.459 秒降至 1.332 秒，PQ 从 6.202 秒降至 5.483 秒。长片 HEVC 波动较大，请在相同负载下比较。

compare-v2.txt 是 FP32 THWC 的同场对照，compare-bf16.txt 是 BF16 转置张量对照。每行依次为高度、模式、帧数、旧版三次秒数、新版三次秒数、旧版中位数、新版中位数、耗时降幅百分比、新版最后一次输出的 Y/U/V PSNR。每组最后一次新版输出都经过解码检查。test_video.py 另对三种 BF16 视图逐样本比对转换结果。

## 复测及第一版历史数据

```text
python -m unittest -v test_video
python benchmark.py
python benchmark.py --height 1080 --frames 61 --dtype float16 --chw --workers 2 4 6
```

本机 i7-9700、32 GB、NVMe，Python 3.12、NumPy 2.5.5、Numba 0.68.1、ImageIO 2.38.2、imageio-ffmpeg 0.8.2。默认基准使用内存中带平移纹理、色块和逐帧编号的合成 FP32 THWC 帧，30 fps。1440p 全长 FP32 输入本身约 9.3 GB。计时包括浮点转换、启动编码器、写入、封装、关闭、样本数检查和替换，不含构造输入、导入、预热、回读测试或强制物理落盘。首次调用另有编译成本，本机首次 8 帧预热约 0.7 至 0.9 秒。

| 输入 | SDR 中位秒数 | PQ 中位秒数 |
|---|---:|---:|
| 1080p 61 帧 | 0.318 | 0.816 |
| 1080p 120 帧 | 0.607 | 1.441 |
| 1080p 210 帧 | 0.999 | 2.492 |
| 1440p 61 帧 | 0.670 | 1.302 |
| 1440p 120 帧 | 1.039 | 2.367 |
| 1440p 210 帧 | 1.745 | 3.939 |

每组 3 次，原始记录见 measurements.txt。每次解码全部帧，检查帧序标记、尺寸、格式、帧率、色彩标签，并用浮点参考公式在各帧不同网格抽样计算 Y/U/V PSNR。参考为相同位深的 4:2:0，指标反映编码和转换实现误差，不涵盖 RGB 到 4:2:0 的色度损失。测试没有使用用户真实素材。
