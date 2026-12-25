# Video-RL

Wan2.2-TI2V-5B **I2V** + 8 步 TDM 蒸馏 LoRA 的 RL 后训练（DiffusionNFT），4×A100 80GB。

目标：**提升相机运动下的补全合理性与清晰度**。训练数据是「人物场景静止、只有相机运动」。

每条训练样本 = **一张首帧图 + 一个描述相机运动的 prompt**。不需要视频。

---

## 0. 先读这一段：验证状态

这个项目是在一台**没有 GPU、没有模型、没有 torch** 的机器上写的。

| 部分 | 状态 |
|---|---|
| 奖励函数（几何/循环/清晰度/运动守卫） | ✅ **已在合成数据上实测验证**（`tests/test_rewards_numpy.py`，15 项全通过） |
| I2V 条件注入 / 逐 token timestep / 损失屏蔽 | ✅ **已验证**（`tests/test_i2v_logic.py`，19 项全通过） |
| 所有 Python 文件语法 | ✅ 已通过 `py_compile` |
| 损失函数数值性质 | ✅ 已验证（零初始化、单调性、最小值） |
| 模型加载 / LoRA 融合 / 采样 / 训练循环 | ⚠️ **未运行过**。写的时候没跑过真实 5B 模型 |
| Wan2.2-5B 的 VAE 压缩率、LoRA 键名、timestep 调度 | ⚠️ **需要你现场核对** |

所以：**第一次上机不要直接开训**，先跑第 3 节的自检。它会把上面这些⚠️逐项打出来。

---

## 1. 为什么是 DiffusionNFT

8 步蒸馏模型不适合 GRPO 系：GRPO 靠「ODE→SDE」注入探索噪声，步数越少每步噪声越粗糙，
主流实现（DanceGRPO 20 步、SAGE-GRPO 整篇论文在修这个）都依赖多步。

DiffusionNFT（[NVlabs/DiffusionNFT](https://github.com/NVlabs/DiffusionNFT)，ICLR 2026 Oral）：

- **solver-agnostic**：不注入探索噪声，8 步按原样采样。
- **训练只需干净样本**：不存采样轨迹，显存省。
- **损失就是加权 flow-matching**，移植自官方实现和 FastVideo 的 Wan 版本。

没有找到支持 Wan2.2-TI2V-5B 的开源 RL 工作，这个项目自己实现了模型接入层。

---

## 2. 奖励设计（针对你的数据专门做的）

### 2.1 为什么不能用通用视频质量奖励

VideoReward 的 MQ 维度、VBench 的 `dynamic_degree` 这类指标**偏好主体运动**。
你的 LoRA 训练数据是主体静止，用它们做 RL 会把模型推向「加戏」，直接破坏 LoRA 学到的东西。

### 2.2 四个奖励

| 奖励 | 权重 | 衡量什么 |
|---|---|---|
| `geometry` | 1.0 | **补全合理性**。对极几何 + 单应，相机移动时新露出的区域是否符合刚性场景 |
| `cycle` | 0.3 | 光流前后向循环一致性，捕捉闪烁和非刚性形变 |
| `sharpness` | 0.3 | 拉普拉斯方差，清晰度 |
| `motion_guard` | 0.5 | **相机运动存在性**。防止「不动就不崩」的刷分陷阱 |

### 2.3 三个非显然的设计点（都是实测后定的）

**几何奖励要乘 RANSAC 内点率。** 只用误差的话，RANSAC 在垃圾匹配点上总能凑出一个模型：

| 样本 | 仅误差 | ×内点率 |
|---|---|---|
| 相机平移（正确） | 0.999 | 0.999 |
| 非刚性扭曲 | 0.483 | **0.245** |
| 逐帧噪声 | 0.451 | **0.231** |

内点率：正确运动 ≈1.0，崩坏时 0.37–0.52。这个门控把「凑出来的模型」和「真的刚性」分开了。

**几何奖励取 min(F误差, H误差)。** 相机纯旋转（摇镜头）时基础矩阵退化、只有单应成立；
有平移时只有对极成立。两者都大才是真崩。实测纯旋转 0.987、推镜头 0.983，都不退化。

**`motion_guard` 权重不能低于 0.5。** 相机不动时几何误差和循环误差都恒为 0，
所以几何/循环奖励在静止画面上**不掉分、甚至略高**（见下表）。安全边际完全来自守卫：

| guard 权重 | 相机平移总分 | 完全静止总分 | 相对差 |
|---|---|---|---|
| 0.2 | 1.644 | 1.453 | **11.6%** ← 太薄 |
| **0.5** | 1.944 | 1.453 | **25.2%** ✅ |

守卫用**二次斜率**：相机减速一半，线性只扣 0.5×权重，二次扣 0.75×权重 ——
对「悄悄减速」这个最可能的退化方向惩罚更重。同时它**只做下限**，达到目标位移即满分，
更大的运动不加分（否则就变成「奖励动得多」了）。

守卫用**稀疏 KLT 而非稠密光流**：实测 20px/帧的平移，稠密 Farneback 测出 58px（失效），
稀疏 KLT 测出 18px（接近真值）。

### 2.4 已知风险

**清晰度奖励会被高频噪声顶到天花板** —— 实测纯噪声视频的拉普拉斯方差是正常画面的 60 倍。
所以权重不超过几何奖励的 1/3，且必须与几何奖励同时用（噪声会被内点率骤降惩罚掉）。

**`cycle` 奖励在大位移下失效** —— Farneback 在帧间位移超过 ~12px（工作分辨率下）时结果不可靠。
相机运动很快时调小 `pair_gap`。

---

## 3. 搬运与安装

### 3.1 打包

```bash
# 在本机
tar czf video-rl.tar.gz --exclude='__pycache__' --exclude='outputs' \
    --exclude='data/prompt_embeds' Video_RL/
```

模型权重不用打包，目标机器上单独放。

### 3.2 目标机器安装

```bash
tar xzf video-rl.tar.gz && cd Video_RL
conda create -n videorl python=3.10 -y && conda activate videorl
pip install torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 3.3 改配置（必填 4 项）

编辑 `configs/wan22_5b_nft.yaml`：

```yaml
model:
  base_model: /data/models/Wan2.2-TI2V-5B-Diffusers    # 底模
  scene_lora: /data/loras/scene_lora                   # 人物/场景 LoRA
  tdm_lora:   /data/loras/tdm_8step_lora               # TDM 少步 LoRA
output:
  dir: outputs/wan22_5b_nft
```

LoRA 路径可以是目录（内含 `.safetensors`）或单个文件。

### 3.4 准备 I2V 数据（必做）

**训练全程不读任何真值视频。** 每条样本 = 一张条件图 + 一个 prompt。
RL 的监督信号来自奖励，数据只提供条件分布和采样起点 —— 所以图像可以是视频抽帧，
也可以是任意现成图像目录。

```bash
# A) 推理时用 Qwen 生成 prompt → 训练也用同一套（推荐，见下）
python scripts/caption_with_qwen.py --images /data/photos \
    --model /data/models/Qwen2.5-VL-7B-Instruct --out caps.jsonl
python scripts/prepare_i2v_data.py --images /data/photos --out data \
    --captions caps.jsonl --prompt_mode bare

# B) 从视频抽首帧 + 运动模板
python scripts/prepare_i2v_data.py --videos /data/train_videos --out data \
    --prompt_mode motion --per_item 3

# C) 纯图像 + 统一 prompt
python scripts/prepare_i2v_data.py --images /data/photos --out data \
    --prompt_mode fixed --fixed_prompt "a person standing still"
```

产物：`data/images/*.jpg` + `data/train.jsonl` + `data/val.jsonl`。

#### 如果推理时用 VLM 生成 prompt：训练必须复现同一套

RL 的条件分布必须和部署时一致。推理用 Qwen 生成 prompt，训练用模板或手写 prompt，
模型见到的分布就不同 —— RL 优化的方向会对不上真实使用场景。

`caption_with_qwen.py` 帮你复用推理流程，**三个东西必须与推理时逐字一致**：

1. **system prompt** —— 从推理代码里抄出来，用 `--system_prompt_file` 传入
2. **解码参数** —— `--temperature 0.0`（贪婪，可复现）与推理时保持一致
3. **输入形式** —— 推理时是「图 + 视频抽帧」给 Qwen，训练时也该给抽帧

先预览再全量跑：

```bash
python scripts/caption_with_qwen.py --images /data/photos \
    --model /data/models/Qwen2.5-VL-7B-Instruct --out caps.jsonl --limit 5
```

脚本支持断点续跑（已生成的跳过）。生成后接 `--prompt_mode bare` ——
**不再拼接运动模板**，否则会污染 Qwen 已经写好的运动描述。

#### prompt 模式：轨迹已由 LoRA 学到时，别再描述运动

相机轨迹如果 LoRA 已经学会了，prompt 的作用是**匹配 LoRA 训练时的分布**，
不是控制轨迹。选错模式会让条件分布偏离训练分布：

| 模式 | 行为 | 适用 |
|---|---|---|
| `motion` | base + 随机运动模板 | LoRA 训练时 prompt 带运动描述 |
| `bare` | base 原样使用，不加运动描述 | 轨迹完全交给 LoRA；**配 Qwen caption 用这个** |
| `fixed` | 全部用 `--fixed_prompt` | LoRA 训练时所有视频共用一条 prompt |

base prompt 来源优先级：`--captions` jsonl > 图像旁同名 `.txt` > 无。

#### 其他要点

- **条件图用 LoRA 训练时见过的那类图像**（视频抽首帧最稳）。用真实照片而 LoRA 训自
  合成数据属于分布外输入 —— 先小规模跑，看奖励是否稳定
- train/val 按**图像源**划分，同一张条件图不会同时出现在两边
- 目标 200~500 条；太少 advantage 会过拟合到少数 prompt
- `--resize_mode none` 适用于比例已与训练分辨率一致的情况，避免拉伸变形

### 3.5 诊断数据质量（强烈建议，尤其当你用合成数据训练时）

**RL 的监督信号来自奖励，不来自数据。** 几何奖励是解析计算的，不需要「正确答案视频」。
所以合成数据对 RL 的影响远小于对 SFT 的影响 —— 但它确实有三个真实限制，
先跑这个诊断量化一下，能省掉后面大量瞎调超参的时间：

```bash
python scripts/diagnose_source.py --config configs/wan22_5b_nft.yaml \
    --groups synth=/data/train_videos real=/data/real_videos gen8=outputs/gen_8step \
    --num 20
```

它把各组视频用同一套奖励打分，对比几何一致性，并给出五种结论之一：

| 结论 | 含义 | 对策 |
|---|---|---|
| 数据是主要瓶颈 | 模型已学会合成数据的几何水平，而该水平本身不够好 | 混入真实首帧图；继续调 RL 超参收益有限 |
| 数据有缺陷但 RL 仍可改进 | 模型还没学会全部 | 正常开训 + 调小 `kl_beta` |
| 数据没问题 | 问题在 LoRA 或蒸馏 | RL 空间大 |
| 蒸馏是主要代价 | 8 步蒸馏损失了几何一致性 | RL 在补蒸馏的债；或重新蒸馏 |
| 无单一瓶颈 | — | 按 README 正常开训 |

**两个关于合成数据的关键提醒**：

1. **不要用合成视频标定 `target_px` / `ref_var`。** 这两个阈值定义了「什么叫好」，
   用有几何缺陷的数据标定会把错误的目标当成标准。标定要用真实视频。
2. **KL 锚点就是你的 LoRA。** 如果 LoRA 已经把合成数据的几何错误学进去了，
   `kl_beta` 会主动阻止你修正它。这种情况下调小 `kl_beta`。

**如果结论是「数据是主要瓶颈」，最便宜的解法是混入真实首帧图** ——
I2V 的条件图不需要配套视频，随便拿真实照片即可（见 3.4）。

### 3.6 标定奖励（必做，两项）

```bash
python scripts/calibrate_reward.py --config configs/wan22_5b_nft.yaml \
    --videos /data/train_videos --num 20
```

把它输出的两项填进配置：

- `rewards.sharpness.params.ref_var` —— 注意是 **0-255 灰度尺度**。
  同一段视频在 `[0,1]` 浮点尺度上方差只有 0.027，在 0-255 上是 1764，差 65025 倍。
- `rewards.motion_guard.params.target_px` —— 训练数据的中位光流幅度（像素/帧）

同时看它打印的几何一致性分布：p25 是你 RL 能接受的起点，p75 是数据的上限。

### 3.7 自检（必做，会拦住绝大多数问题）

```bash
python scripts/check_setup.py --config configs/wan22_5b_nft.yaml
```

重点看这几条：

1. **LoRA 键名**能否和底模对上（搬运后最常见的报错）
2. **`target_regex` 匹配到几个模块** —— 少于 8 个说明正则错了，它会打印全部 Linear 名字供你调
3. **8 步 timestep** —— 把打印出来的 `timesteps` 和你 TDM 蒸馏时用的对一遍
4. **VAE 压缩率** —— 应为 `temporal=4 spatial=16`（5B 是高压缩 VAE），不是就说明底模不对
5. **I2V 通路** —— `expand_timesteps=True`、`image_dim=None`（TI2V-5B 不用 CLIP image encoder）
6. **dry run** —— 含 I2V 条件注入、逐 token timestep、首帧 mask、`student == old == reference` 校验

**timestep 调度是最容易出错的地方。** 你的 8 步模型只在那 8 个 timestep 上有定义，
RL 训练时加噪必须落在同一批 timestep 上，否则 old/reference 的预测是垃圾值，训练直接崩。
配置里 `flow_shift: auto` 是按底模 scheduler 推的，**未必等于你 TDM 蒸馏时用的**。
最稳的做法是从蒸馏脚本里抄出那 8 个确切值填进 `explicit_timesteps`：

```yaml
sampling:
  explicit_timesteps: [1000.0, 937.5, 875.0, 812.5, 750.0, 687.5, 625.0, 562.5]
```

### 3.8 预编码输入

```bash
python scripts/precompute_inputs.py --config configs/wan22_5b_nft.yaml
```

把 umT5 文本 embedding 和**首帧图的 VAE 条件 latent** 都存盘。
训练时不用再放文本编码器（约省 11GB/卡），也不用重复编码首帧。

换 `data.height/width` 后首帧缓存会失效（key 含分辨率），需重跑。

### 3.9 开训

```bash
torchrun --nproc_per_node=4 -m videorl.train --config configs/wan22_5b_nft.yaml
```

---

## 4. I2V 的实现要点

TI2V-5B 的 I2V 走 diffusers 的 `expand_timesteps` 路径，**不用 CLIP image encoder**：

1. 首帧图经 VAE 编码成 `condition`，形状 `(1, z, 1, lh, lw)`（只有 1 个 latent 帧）
2. `first_frame_mask` 形状 `(1,1,nf,lh,lw)`，**第 0 个 latent 帧为 0，其余为 1**
3. 模型输入 `= (1-mask)*condition + mask*latents` —— 首帧位置永远是干净的条件
4. **timestep 是逐 token 的 `(batch, seq_len)`**，首帧 token 恒为 0，其余才是当前 t

第 4 点最容易漏 —— 传标量 timestep 给 TI2V-5B 会得到完全错误的输出。
`tests/test_i2v_logic.py` 专门验证了这些（token 数 5070、首帧 token = 0 等）。

**损失只对非首帧位置计算。** 首帧恒等于给定条件，不是模型生成的内容，
计入损失会稀释信号（实测：不屏蔽时首帧极端值会把损失从 1.0 拉到 76770）。

**所有奖励都跳过首帧**（`skip_first: 1`）。首帧是给定图，它的一致性和清晰度不该算模型的功 ——
实测破坏首帧会让几何得分从 0.999 掉到 0.749，跳过后两者完全一致。

---

## 5. 架构

```
videorl/
  config.py      YAML 配置（支持点号访问 + 命令行覆盖）
  models.py      加载底模、融合你的 2 个 LoRA、挂 RL 用的 student/old 适配器
  timesteps.py   8 步调度（explicit / flow_shift / auto 三种来源）
  sampler.py     少步 Euler 采样、I2V 条件注入、逐 token timestep
  nft.py         DiffusionNFT 损失（移植自官方 + FastVideo）
  rewards.py     四个奖励
  data.py        I2V 样本（首帧图+prompt）、文本/条件缓存
  train.py       训练主循环
scripts/
  caption_with_qwen.py  用 Qwen-VL 生成 prompt（复现推理流程）
  prepare_i2v_data.py   构建 jsonl（支持视频抽帧 / 纯图像目录）
  precompute_inputs.py  预编码文本 embedding + 首帧条件 latent
  check_setup.py        首次运行自检
  diagnose_source.py    诊断几何损失来源（数据 / 蒸馏 / LoRA 容量）
  calibrate_reward.py   标定 ref_var / target_px
tests/
  test_rewards_numpy.py 奖励的纯 CPU 验证（已通过）
  test_i2v_logic.py     I2V 逻辑验证（已通过）
  test_rewards.py       torch 版测试（需装 torch）
```

### 5.1 LoRA 布局（省显存的关键）

你的两个 LoRA **融合进底模并永久固定**，成为 RL 的 KL 参考点。RL 只训一个新 LoRA，
分成三个命名适配器共享同一份 5B 底模权重：

- `student` —— 可训练
- `old` —— 冻结，采样用的策略副本，每步从 student 同步
- reference —— 不建适配器，用 `disable_adapters()` 表示（即融合后的原始模型）

底模只存一份，三个副本只差几十 MB LoRA 权重。

### 5.2 一轮迭代

1. 用 `old` 按 8 步采 `samples_per_step × group_size` 个视频（I2V 带首帧条件）
2. 奖励函数逐个打分
3. 组内标准化算 advantage
4. 对每个样本在**推理时的 8 个 timestep** 上加噪，student/old/reference 各前向一次，
   算 NFT 损失（只在非首帧位置）
5. 梯度累积后更新，`student → old` 同步

---

## 6. 调参

### 6.1 显存（4×A100 80GB）

默认 `num_frames=49`（2 秒@24fps）。OOM 就按这个顺序降：

1. `data.num_frames` 49 → 33 → 25
2. `rl.group_size` 4 → 2（同时把 `samples_per_step` 提到 2，保持组数不变）
3. `data.width/height` 832×480 → 624×352
4. `lora.rank` 32 → 16

### 6.2 关键超参

| 参数 | 默认 | 说明 |
|---|---|---|
| `rl.beta` | 0.1 | NFT 正/负外推系数，越大越激进。崩了降到 0.05 |
| `rl.kl_beta` | 1e-4 | 对 reference 的 KL 约束。画面跑偏就调大 |
| `train.lr` | 1e-5 | LoRA + 少步模型，不要超过 2e-5 |
| `rl.adv_std_floor` | 1e-3 | 组内奖励几乎无差异时不放大噪声 |
| `rl.timestep_indices` | null | null = 全用 8 个。收窄可只训部分步 |

### 6.3 训练中看什么

日志每步打印：

```
step  120/300 | rew 1.944 (geo 0.999 sharp 0.512 guard 1.000) | loss 0.0123 kl 0.00012 | gn 0.85 | 43.2s
```

**危险信号**：

- `guard` 持续下降 → 模型在学「不动」。提高 `motion_guard.weight` 或检查 `target_px` 标定
- `geo` 上升但肉眼看画面变糊 → 奖励被刷。降 `sharpness.weight`
- `kl` 快速上升 → 偏离参考模型太远。提高 `kl_beta`
- `loss` 变 NaN → timestep 调度不对（见 3.5），或 `beta` 太大

`outputs/wan22_5b_nft/samples/` 里每 10 步存一个采样视频，**一定要肉眼看**。

---

## 7. 跑测试

```bash
# 纯 CPU，不需要 torch 和 GPU
python tests/test_rewards_numpy.py   # 奖励逻辑，15 项
python tests/test_i2v_logic.py       # I2V 条件注入与损失屏蔽，19 项

# 完整版（需 torch）
python -m pytest tests/test_rewards.py -v
```

`tests/test_rewards_numpy.py` 是 `videorl/rewards.py` 去掉 torch 的等价实现。
**改奖励时请同步改这两处并跑一遍** —— 这是唯一能在没 GPU 的机器上防回归的手段。

---

## 8. 参考

- [NVlabs/DiffusionNFT](https://github.com/NVlabs/DiffusionNFT) — 方法原文（ICLR 2026 Oral）
- [hao-ai-lab/FastVideo](https://github.com/hao-ai-lab/FastVideo) — Wan 上的 DiffusionNFT 实现，损失移植自此
- [KupynOrest/epipolar-dpo](https://github.com/KupynOrest/epipolar-dpo) — 对极几何奖励（TMLR）
- [LiZizun/GeoAlign](https://github.com/LiZizun/GeoAlign) — Metric-3D 相机轨迹奖励
- [KlingAIResearch/VideoAlign](https://github.com/KlingAIResearch/VideoAlign) — VideoReward（本项目未用，见 2.1）
