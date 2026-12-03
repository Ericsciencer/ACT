# Action Chunking with Transformers (ACT) | 动作分块 Transformer

### 选择语言 | Language

[中文简介](#简介) | [English](#introduction)

### 结果 | Result

**仿真：双手传方块。** 50 条脚本示范，每条 400 步、8 秒。按 8:2 分成训练 40 条、验证 10 条。训练 2000 个 epoch，种子 0。第 0 个 epoch 验证损失冲到约 59，训练损失约 24，这一跳主要来自 KL。第 1995 个 epoch 验证损失最低，0.04975，其中 L1 是 0.031，KL 是 0.002。同一个 epoch 的训练损失是 0.126，L1 0.045，KL 0.008。跑完时验证损失停在 0.05 到 0.10 之间来回跳，验证集只有 10 条，所以橙色曲线比蓝色毛。KL 在前几十个 epoch 掉到 0 附近，后面的损失几乎就是动作的 L1。

训练损失：

<img width="640" height="480" alt="image" src="https://github.com/user-attachments/assets/0eff849d-2ff2-4fce-9641-2105e933e14c" />


L1 和 KL：

<img width="640" height="480" alt="image" src="https://github.com/user-attachments/assets/014fea9c-582a-47c7-afc2-50f5febcb7c4" />


<img width="640" height="480" alt="image" src="https://github.com/user-attachments/assets/0d3bb0b6-d63c-4b75-8e79-82ac2a97b0e9" />


**第 0 条评估回合的关节。** 下图是 `policy_best.ckpt` 在仿真里走出的一条回合。蓝线是关节实际位置，橙线是策略发出的目标。12 个手臂关节两条线贴在一起。左夹爪在大约第 250 步之后目标收到 0，实际位置停在 0.7 附近；右夹爪在大约第 180 步目标收到 0，实际位置只落到 0.5 附近。不加时间集成时每 100 步才重新预测一次，曲线在整百步附近有折角。

开环分块：
<img width="1400" height="2800" alt="image" src="https://github.com/user-attachments/assets/651725ff-eb7d-41c8-a839-7393c7f91a27" />




加上 `--temporal_agg` 之后，每个控制周期都预测一次再加权。手臂目标更顺，整百步上的折角少了。两个夹爪仍是目标在合拢、实际关节跟不上。

时间集成：

<img width="1400" height="2800" alt="image" src="https://github.com/user-attachments/assets/15baa53a-212a-46bd-85e5-2c05253cd215" />


| 验证损失 | 这一轮里看到的现象 |
| --- | --- |
| 约 59（第 0 个 epoch） | KL 约 5.8，乘上权重 10 之后把总损失抬起来。L1 接近 1 |
| 约 0.05（第 1995 个 epoch，最低） | L1 0.031，KL 0.002。手臂指令跟得上，夹爪在合拢段落后 |
| 0.05–0.10（第 2000 个 epoch 前后） | 训练 L1 停在 0.04 附近，验证集太小，损失在最低值上下跳 |


---

## 简介

动作分块 Transformer（Action Chunking with Transformers，简称 ACT）由 **Tony Z. Zhao、Vikash Kumar、Sergey Levine 和 Chelsea Finn** 在 RSS 2023 提出。论文要解决的是双手细粒度操作：同一画面可以对应好几种合理的做法，一步一步地预测又容易在动作中间停住。ACT 一次预测未来一整段动作，训练时用一个小的条件变分自编码器把「这段动作自己的做法」收成潜变量。

生成过程是

```
z ~ N(0, I)
a_{t:t+k} ~ p(a_{t:t+k} | o_t, z)
```

`o_t` 是当前图像和当前关节，`a_{t:t+k}` 是接下来 k 步的关节目标。训练时识别网络同时看当前关节和这段未来动作，近似后验 `q(z | qpos, a)`。先验是固定的标准正态，不随条件改变。目标是动作上的 L1，加上后验对标准正态的 KL。采样用重参数化，`z = μ + ε ⊙ σ`。测试时不再走识别网络，`z` 直接置 0，也就是取先验的均值。

本仓库跑的是论文里的仿真任务「传方块」：两台 ViperX 300，右手抓起桌上的方块，交到左手。控制频率 50 Hz，一步 0.02 秒，一条回合 400 步、8 秒。模型一次预测 100 步，也就是未来 2 秒。代码在 `act/`，模型从 DETR 改来，放在 `act/detr/`。

## 架构

模型分成识别网络和策略网络。训练时两条都走。推理时识别网络关掉，`z` 置 0，只留策略网络。

```
qpos, a_{0:99} → q(z | qpos, a) → μ, log σ² → z = μ + ε σ
image, qpos, z → Transformer → â_{0:99}
```

- **识别网络 q(z|qpos, a)**：只在训练和验证时用。当前 14 维关节和未来 100 步动作各过一个 `Linear(14, 512)`，前面再拼一个可学习的 CLS，序列长度是 102。4 层 Transformer encoder、8 头、前馈宽度 3200。只取 CLS 的输出，`Linear(512, 64)` 切成 32 维均值和 32 维对数方差。填充步通过 key padding mask 丢掉。
- **重参数化**：`z = μ + ε ⊙ exp(0.5 · log σ²)`，`ε ~ N(0, I)`。推理时 `z` 是全 0，再过 `Linear(32, 512)` 送进策略网络。这个线性层有偏置，所以送进去的向量不是全 0。
- **视觉主干**：一张顶视 RGB，`480×640`。像素先除以 255，再按 ImageNet 的均值和方差归一化。ResNet18 总步长 32，只留 `layer4`，得到 `512×15×20`。15×20 = 300 个视觉 token。`1×1` 卷积把通道留在 512。BatchNorm 换成冻结的 `FrozenBatchNorm2d`。
- **策略网络**：300 个视觉 token 前面拼上 `z` 和当前关节，一共 302 个记忆 token。4 层 encoder 做自注意力。100 个可学习的动作 query 进 decoder，每个 query 对应未来的一个时间步。配置是 7 层 decoder、8 头、前馈宽度 3200。`return_intermediate_dec=True` 时 7 层输出堆成 `(7, batch, 100, 512)`。`DETRVAE` 末尾的 `[0]` 取到的是第 1 层。后面 6 层会算，动作头没有读它们。动作头是 100 个 query 共用的 `Linear(512, 14)`。
- **损失**：动作和预测都在数据集的标准化空间里。L1 是逐元素绝对误差，`is_pad` 为真的时间步先乘 0，再对整个张量取平均。KL 是 32 维对角高斯到标准正态的闭式，先在维度上求和，再对 batch 取平均。总损失是 `L1 + 10 × KL`。每个样本抽 1 次 `z`。

`is_pad` 标记「从这一帧再往后看，100 步里哪些是回合结束之后补出来的」。一条回合只有 400 步，起点抽在第 350 步时，后 50 步是填充。补出来的原始值是 0，减均值除标准差之后并不是 0，所以要乘掉。

参数量按 `policy_best.ckpt` 里 `requires_grad` 的权重计算，冻结的 BatchNorm 和正弦位置编码缓冲不算在内。

| | 传方块，这一轮 |
| --- | --- |
| 参数量 | 83,923,087 |
| 观测 | 顶视 `480×640` RGB，加 14 维关节 |
| 输出 | 未来 100 步，每步 14 维关节目标 |
| 潜变量 | 32，推理时置 0 |
| 损失 | 标准化动作上的 L1，加 `10 × KL` |
| 训练 | 2000 epoch，batch 8，AdamW，学习率 `1e-5`，种子 0 |

优化器是 AdamW，权重衰减 `1e-4`。骨干网络的学习率同样是 `1e-5`。数据划分在模型初始化之前完成，用的是写死的种子 1，所以 40 条训练、10 条验证不随 `--seed` 改变。`--seed 0` 管的是模型初始化和训练循环。

更多架构细节查看文章：[ACT深入浅出](https://blog.csdn.net/Eric005/article/details/171662976?fromshare=blogdetail&sharetype=blogdetail&sharerId=171662976&sharerefer=PC&sharesource=Eric005&sharefrom=from_link)

## 数据集

### 传方块 `sim_transfer_cube_scripted`

两台 ViperX 300 面对面。右手把桌上的红色方块抓起来，递到左手。方块的水平位置每次重置时在一个小范围内重采样，高度固定。

- **规模**：50 条，在 `data/sim_transfer_cube_scripted/episode_0.hdf5` 到 `episode_49.hdf5`。每条约 370 MB，50 条约 18 GB。训练 40 条，验证 10 条。
- **一条回合里有什么**：`observations/images/top` 是 `(400, 480, 640, 3)` 的 uint8，`observations/qpos` 和 `action` 都是 `(400, 14)` 的 float32。相机只有 `top`。
- **14 维的顺序**：左臂、右臂各 7 个数，依次是腰、肩、肘、前臂旋转、腕摆、腕转、夹爪。夹爪已经归一化，0 附近是合拢，1 附近是张开。`qpos` 是当前关节，`action` 是这一步要去的目标关节。模型回归的是 action。
- **预处理**：图像除以 255，进网络前再做 ImageNet 归一化。关节和动作用 50 条一起算出的均值和标准差做标准化，标准差裁到不低于 `1e-2`。统计量写到 `ckpt/transfer_cube/dataset_stats.pkl`，评估时用同一份把网络输出乘回去。
- **采样**：每个样本随机抽一个起点，只给网络这一帧的图像和关节，监督是之后的 100 步动作。窗口可以重叠。尾巴不够 100 步时用 `is_pad` 标出来。
- **奖励**：看接触，不看关节误差。0 还没碰到方块，1 右手碰到，2 右手把方块抬离桌面，3 左手碰到，4 左手夹着并且方块不在桌上。一条回合成功，是这 400 步里的最高奖励等于 4。

官方示范在 Google Drive：[scripted 和 human 的仿真数据](https://drive.google.com/drive/folders/1gPR03v05S1xiInoVJn7G7VJ9pDCnxq9O)。论文页面：[https://tonyzhaozh.github.io/aloha/](https://tonyzhaozh.github.io/aloha/)。

## 安装与使用

训练和评估都调用了 `.cuda()`，需要一块 NVIDIA GPU。下面的命令在仓库根目录和 `act/` 之间切换，根目录指的是本 README 所在的这一层。

这一轮实际用的环境是 Python 3.10.21、PyTorch 2.11.0+cu128、torchvision 0.26.0、MuJoCo 2.3.7、dm_control 1.0.14。`act/conda_env.yaml` 是上游的旧 pin（Python 3.9、PyTorch 2.0、CUDA 11.8），和这一轮不是同一套。PyTorch 要装成和本机 CUDA 驱动匹配的版本，其余包可以按下面的版本装。

### 1. 环境

```bash
conda create -n aloha python=3.10 -y
conda activate aloha
pip install torch torchvision
pip install mujoco==2.3.7 dm_control==1.0.14
pip install pyquaternion pyyaml rospkg pexpect
pip install opencv-python matplotlib einops packaging h5py ipython gdown
cd act/detr && pip install -e .
```

`pip install -e .` 让 `import detr` 从 `act/detr` 解析。之后的训练命令都在 `act/` 目录下执行。

### 2. 数据放哪

打开 `act/constants.py`，把 `DATA_DIR` 改成这台机器上的数据目录。文件里现在写的是绝对路径，换机器之后不改，训练会直接找不到 hdf5。

```python
DATA_DIR = '<path to this repo>/data'
```

这一轮的任务键是 `sim_transfer_cube_scripted`：`num_episodes = 50`，`episode_len = 400`，`camera_names = ['top']`。相机名要和 hdf5 里的 `observations/images` 一致。

下载官方示范。脚本在仓库根目录，按 Google Drive 上的目录原样放到 `data/`，磁盘剩余空间低于约 8.5 GB 时会停。

```bash
conda activate aloha
python download_official_data.py
```

也可以自己在仿真里录 50 条脚本示范。在 `act/` 下执行：

```bash
python3 record_sim_episodes.py \
  --task_name sim_transfer_cube_scripted \
  --dataset_dir <DATA_DIR>/sim_transfer_cube_scripted \
  --num_episodes 50
```

加上 `--onscreen_render` 可以在屏幕上看采集。看已有的一条：

```bash
python3 visualize_episodes.py \
  --dataset_dir <DATA_DIR>/sim_transfer_cube_scripted \
  --episode_idx 0
```

### 3. 训练

在 `act/` 下执行。这一轮的权重和曲线写到仓库根目录的 `ckpt/transfer_cube/`。

```bash
python3 imitate_episodes.py \
  --task_name sim_transfer_cube_scripted \
  --ckpt_dir ../ckpt/transfer_cube \
  --policy_class ACT \
  --kl_weight 10 --chunk_size 100 --hidden_dim 512 \
  --batch_size 8 --dim_feedforward 3200 \
  --num_epochs 2000 --lr 1e-5 --seed 0
```

| 参数 | 这一轮 | 作用 |
| --- | --- | --- |
| `--task_name` | `sim_transfer_cube_scripted` | 从 `constants.py` 读数据目录、回合长度、相机名 |
| `--ckpt_dir` | `../ckpt/transfer_cube` | 权重、标准化统计量、损失曲线、评估视频 |
| `--policy_class` | `ACT` | 另有 `CNNMLP`，ResNet 拉直后接 MLP，只预测当前一步 |
| `--kl_weight` | `10` | 总损失 = L1 + kl_weight × KL |
| `--chunk_size` | `100` | 一次预测的步数，也是 decoder 的 query 数 |
| `--hidden_dim` | `512` | Transformer 宽度 |
| `--dim_feedforward` | `3200` | 前馈中间层宽度 |
| `--batch_size` | `8` | 训练和验证用同一个 batch。40 条训练数据每个 epoch 走 5 个 batch |
| `--num_epochs` | `2000` | 每 100 个 epoch 存一次权重并刷新曲线 |
| `--lr` | `1e-5` | AdamW。骨干网络学习率在代码里也是 `1e-5`，权重衰减 `1e-4` |
| `--seed` | `0` | 模型初始化。40/10 的划分在此之前用种子 1 定死 |

每个 epoch 先在 10 条验证集上算损失，验证损失创新低时把权重留在内存里。训练结束写出：

- `policy_best.ckpt`，验证损失最低的那一轮。这一轮是第 1995 个 epoch，验证损失 0.049754
- `policy_last.ckpt`，最后一轮
- `policy_epoch_<N>_seed_0.ckpt`，每 100 个 epoch 一个，外加最佳轮
- `dataset_stats.pkl`
- `train_val_loss_seed_0.png`、`train_val_l1_seed_0.png`、`train_val_kl_seed_0.png`

一个权重文件大约 336 MB。2000 个 epoch 在这一轮大约 40 分钟量级，具体看 GPU。

### 4. 评估

同一条命令末尾加 `--eval`。它只读 `policy_best.ckpt`，在仿真里跑 50 条、每条 400 步，然后退出，不会继续训练。评估自己的随机种子是 1000，方块初始位置可以复现。

```bash
python3 imitate_episodes.py \
  --task_name sim_transfer_cube_scripted \
  --ckpt_dir ../ckpt/transfer_cube \
  --policy_class ACT \
  --kl_weight 10 --chunk_size 100 --hidden_dim 512 \
  --batch_size 8 --dim_feedforward 3200 \
  --num_epochs 2000 --lr 1e-5 --seed 0 \
  --eval
```

默认每 100 步问一次网络，然后开环执行这 2 秒。一条 8 秒的回合在第 0、100、200、300 步各预测一次。视频写到 `ckpt/transfer_cube/video0.mp4` 直到 `video49.mp4`。成功率写到 `result_policy_best.txt`。`--onscreen_render` 打开实时画面。

每 0.02 秒预测一次，并把过去各次预测加权成当前这一拍，再加 `--temporal_agg`：

```bash
python3 imitate_episodes.py \
  --task_name sim_transfer_cube_scripted \
  --ckpt_dir ../ckpt/transfer_cube \
  --policy_class ACT \
  --kl_weight 10 --chunk_size 100 --hidden_dim 512 \
  --batch_size 8 --dim_feedforward 3200 \
  --num_epochs 2000 --lr 1e-5 --seed 0 \
  --eval --temporal_agg
```

加权在 `eval_bc` 里。对当前时刻，把已经写进这一列的预测从旧到新排好，`j = 0` 是最旧的一条：

```
w_j = exp(-0.01 * j) / sum_k exp(-0.01 * k)
```

`k = 0.01` 衰减很慢。窗口攒满 100 条时，最旧一条的权重大约是最新一条的 2.7 倍。时间集成只出现在评估里，训练损失不含这一项。

执行前用 `dataset_stats.pkl` 把标准化动作乘回标准差、加回均值。环境收到的是 14 维绝对关节目标。

---

## Introduction

Action Chunking with Transformers (ACT) was introduced by **Tony Z. Zhao, Vikash Kumar, Sergey Levine, and Chelsea Finn** at RSS 2023. The paper studies fine-grained bimanual manipulation. One observation can have several valid ways to continue, and predicting a single step at a time tends to hesitate mid-motion. ACT predicts a whole future chunk at once. During training a small conditional variational autoencoder folds the style of that chunk into a latent variable.

The generative story is

```
z ~ N(0, I)
a_{t:t+k} ~ p(a_{t:t+k} | o_t, z)
```

`o_t` is the current image and the current joints. `a_{t:t+k}` is the next k joint targets. During training a recognition network sees the current joints and the future chunk and approximates `q(z | qpos, a)`. The prior is a fixed standard normal. The objective is an L1 loss on the actions plus the KL from that posterior to the standard normal. Sampling uses the reparameterization `z = μ + ε ⊙ σ`. At test time the recognition network is skipped and `z` is set to zeros, the mean of the prior.

This repository runs the simulated Transfer Cube task from the paper. Two ViperX 300 arms face each other. The right arm picks a cube off the table and passes it to the left hand. Control runs at 50 Hz, so one step is 0.02 seconds. An episode is 400 steps, 8 seconds. The model predicts 100 steps, the next 2 seconds. The code lives in `act/`. The model is a DETR variant in `act/detr/`. Layer-by-layer shapes and the matching line numbers are in [ACT讲解.md](ACT讲解.md).

## Architecture

The model has a recognition network and a policy network. Training uses both. Inference turns the recognition network off, sets `z` to zeros, and keeps the policy network.

```
qpos, a_{0:99} → q(z | qpos, a) → μ, log σ² → z = μ + ε σ
image, qpos, z → Transformer → â_{0:99}
```

- **Recognition network q(z|qpos, a)**: Used for training and validation. The current 14-dimensional joints and the next 100 action steps each pass through a `Linear(14, 512)`. A learned CLS token is prepended, so the sequence length is 102. A 4-layer Transformer encoder with 8 heads and feed-forward width 3200 follows. Only the CLS output is kept. `Linear(512, 64)` splits into a 32-dimensional mean and a 32-dimensional log-variance. Padded steps are dropped with a key padding mask.
- **Reparameterization**: `z = μ + ε ⊙ exp(0.5 · log σ²)`, with `ε ~ N(0, I)`. At inference `z` is all zeros and then goes through `Linear(32, 512)`. That linear layer has a bias, so the vector that enters the policy is not all zeros.
- **Vision backbone**: One top-down RGB image, `480×640`. Pixels are divided by 255 and then normalized with the ImageNet mean and standard deviation. ResNet18 has a total stride of 32. Only `layer4` is kept, giving `512×15×20`. That is 300 visual tokens. A `1×1` convolution leaves the width at 512. BatchNorm is replaced by frozen `FrozenBatchNorm2d`.
- **Policy network**: The 300 visual tokens are prefixed with `z` and the current joints, 302 memory tokens in total. A 4-layer encoder runs self-attention. One hundred learned action queries enter the decoder. Each query is one future time step. The decoder is configured as 7 layers, 8 heads, feed-forward width 3200. With `return_intermediate_dec=True` the seven layers stack to `(7, batch, 100, 512)`. The `[0]` at the end of `DETRVAE` reads layer 1. The later six layers are computed. The action head does not read them. The action head is a `Linear(512, 14)` shared by the 100 queries.
- **Loss**: Actions and predictions are both in the dataset's normalized space. L1 is the element-wise absolute error. Time steps with `is_pad` set are multiplied by 0, then the mean is taken over the whole tensor. The KL is the closed form from a 32-dimensional diagonal Gaussian to a standard normal, summed over dimensions and averaged over the batch. The total loss is `L1 + 10 × KL`. Each sample draws `z` once.

`is_pad` marks which of the 100 future steps were padded past the end of the episode. An episode has 400 steps. A window that starts at step 350 has 50 padded steps. The raw pad value is 0. After mean-std normalization it is not 0, so those steps are zeroed in the loss.

The parameter count is the `requires_grad` weights in `policy_best.ckpt`. Frozen BatchNorm buffers and the sinusoidal position-encoding buffer are excluded.

| | Transfer Cube, this run |
| --- | --- |
| Parameters | 83,923,087 |
| Observation | top RGB `480×640`, plus 14 joint positions |
| Output | 100 future steps, 14 joint targets each |
| Latent size | 32, set to 0 at inference |
| Loss | L1 on normalized actions, plus `10 × KL` |
| Training | 2000 epochs, batch 8, AdamW, learning rate `1e-5`, seed 0 |

The optimizer is AdamW with weight decay `1e-4`. The backbone learning rate is also `1e-5`. The train/validation split happens before model initialization and uses a hardcoded seed of 1, so the 40/10 split does not follow `--seed`. `--seed 0` controls model initialization and the training loop.

## Dataset

This run uses only the scripted Transfer Cube demonstrations. The task table still lists human demonstrations and bimanual insertion. Those hdf5 files are not in `data/` for this run.

### Transfer Cube, `sim_transfer_cube_scripted`

Two ViperX 300 arms face each other. The right arm picks a red cube off the table and passes it to the left hand. On each reset the cube's horizontal position is resampled inside a small range. The height stays fixed.

- **Scale**: 50 episodes, `data/sim_transfer_cube_scripted/episode_0.hdf5` through `episode_49.hdf5`. Each file is about 370 MB. Fifty files are about 18 GB. Training uses 40, validation uses 10.
- **What one episode holds**: `observations/images/top` is uint8 of shape `(400, 480, 640, 3)`. `observations/qpos` and `action` are float32 of shape `(400, 14)`. The only camera is `top`.
- **The 14 numbers**: seven for the left arm, then seven for the right: waist, shoulder, elbow, forearm roll, wrist angle, wrist rotate, gripper. The gripper is already normalized. Values near 0 are closed, values near 1 are open. `qpos` is the current joint state. `action` is the joint target for this step. The model regresses action.
- **Preprocessing**: Images are divided by 255, then ImageNet-normalized inside the policy. Joints and actions are normalized with the mean and standard deviation of all 50 episodes. The standard deviation is clipped at `1e-2`. The stats are written to `ckpt/transfer_cube/dataset_stats.pkl` and reused at evaluation to undo the normalization.
- **Sampling**: Each sample draws a start step. The network sees that frame's image and joints. The supervision is the next 100 action steps. Windows may overlap. A tail shorter than 100 steps is marked with `is_pad`.
- **Reward**: Contact, not joint error. 0 means the cube has not been touched, 1 means the right gripper has touched it, 2 means the right arm has lifted it off the table, 3 means the left gripper has touched it, 4 means the left gripper is holding it and the cube is off the table. An episode succeeds when the highest reward over the 400 steps equals 4.

Official demonstrations on Google Drive: [scripted and human sim data](https://drive.google.com/drive/folders/1gPR03v05S1xiInoVJn7G7VJ9pDCnxq9O). Project page: [https://tonyzhaozh.github.io/aloha/](https://tonyzhaozh.github.io/aloha/).

## Install and run

Training and evaluation both call `.cuda()`, so an NVIDIA GPU is required. Commands below move between the repository root and `act/`. The root is the directory that contains this README.

This run used Python 3.10.21, PyTorch 2.11.0+cu128, torchvision 0.26.0, MuJoCo 2.3.7, and dm_control 1.0.14. `act/conda_env.yaml` is the upstream pin (Python 3.9, PyTorch 2.0, CUDA 11.8) and is not the environment of this run. Install a PyTorch build that matches the local CUDA driver. The other packages can follow the versions below.

### 1. Environment

```bash
conda create -n aloha python=3.10 -y
conda activate aloha
pip install torch torchvision
pip install mujoco==2.3.7 dm_control==1.0.14
pip install pyquaternion pyyaml rospkg pexpect
pip install opencv-python matplotlib einops packaging h5py ipython gdown
cd act/detr && pip install -e .
```

`pip install -e .` makes `import detr` resolve to `act/detr`. Run the training commands from `act/`.

### 2. Where the data goes

Open `act/constants.py` and set `DATA_DIR` to the data directory on this machine. The file currently contains an absolute path. On another machine, training will not find the hdf5 files until that line is changed.

```python
DATA_DIR = '<path to this repo>/data'
```

The task key for this run is `sim_transfer_cube_scripted`: `num_episodes = 50`, `episode_len = 400`, `camera_names = ['top']`. The camera name has to match `observations/images` inside the hdf5 files.

Download the official demonstrations. The script lives at the repository root. It writes the Drive layout under `data/` and stops when free disk space falls below about 8.5 GB.

```bash
conda activate aloha
python download_official_data.py
```

Or record 50 scripted episodes in simulation, from `act/`:

```bash
python3 record_sim_episodes.py \
  --task_name sim_transfer_cube_scripted \
  --dataset_dir <DATA_DIR>/sim_transfer_cube_scripted \
  --num_episodes 50
```

Add `--onscreen_render` to watch collection. To view an episode that is already on disk:

```bash
python3 visualize_episodes.py \
  --dataset_dir <DATA_DIR>/sim_transfer_cube_scripted \
  --episode_idx 0
```

### 3. Training

Run from `act/`. This run writes weights and curves to `ckpt/transfer_cube/` at the repository root.

```bash
python3 imitate_episodes.py \
  --task_name sim_transfer_cube_scripted \
  --ckpt_dir ../ckpt/transfer_cube \
  --policy_class ACT \
  --kl_weight 10 --chunk_size 100 --hidden_dim 512 \
  --batch_size 8 --dim_feedforward 3200 \
  --num_epochs 2000 --lr 1e-5 --seed 0
```

| Flag | This run | What it does |
| --- | --- | --- |
| `--task_name` | `sim_transfer_cube_scripted` | Reads the data directory, episode length, and camera names from `constants.py` |
| `--ckpt_dir` | `../ckpt/transfer_cube` | Weights, normalization stats, loss curves, evaluation videos |
| `--policy_class` | `ACT` | `CNNMLP` is the other option: a flattened ResNet plus an MLP that predicts one step |
| `--kl_weight` | `10` | Total loss = L1 + kl_weight × KL |
| `--chunk_size` | `100` | Steps predicted at once, and the number of decoder queries |
| `--hidden_dim` | `512` | Transformer width |
| `--dim_feedforward` | `3200` | Feed-forward hidden width |
| `--batch_size` | `8` | Shared by training and validation. Forty training episodes make 5 batches per epoch |
| `--num_epochs` | `2000` | A checkpoint is saved and the curves are redrawn every 100 epochs |
| `--lr` | `1e-5` | AdamW. The backbone learning rate in code is also `1e-5`. Weight decay is `1e-4` |
| `--seed` | `0` | Model initialization. The 40/10 split was already fixed with seed 1 |

Each epoch first evaluates the 10 validation episodes. A new lowest validation loss is kept in memory. When training ends the directory contains:

- `policy_best.ckpt`, the lowest validation loss. In this run that is epoch 1995, validation loss 0.049754
- `policy_last.ckpt`, the final epoch
- `policy_epoch_<N>_seed_0.ckpt`, every 100 epochs, plus the best epoch
- `dataset_stats.pkl`
- `train_val_loss_seed_0.png`, `train_val_l1_seed_0.png`, `train_val_kl_seed_0.png`

One weight file is about 336 MB. These 2000 epochs took on the order of 40 minutes on the GPU used for this run.

### 4. Evaluation

Add `--eval` to the same command. It loads `policy_best.ckpt`, rolls out 50 episodes of 400 steps in simulation, and exits. It does not keep training. Evaluation uses its own seed, 1000, so the cube positions can be repeated.

```bash
python3 imitate_episodes.py \
  --task_name sim_transfer_cube_scripted \
  --ckpt_dir ../ckpt/transfer_cube \
  --policy_class ACT \
  --kl_weight 10 --chunk_size 100 --hidden_dim 512 \
  --batch_size 8 --dim_feedforward 3200 \
  --num_epochs 2000 --lr 1e-5 --seed 0 \
  --eval
```

By default the network is queried every 100 steps and that 2-second chunk is executed open-loop. An 8-second episode is queried at steps 0, 100, 200, and 300. Videos go to `ckpt/transfer_cube/video0.mp4` through `video49.mp4`. The success rate goes to `result_policy_best.txt`. `--onscreen_render` turns on the live view.

To predict every 0.02 seconds and blend past predictions into the current action, add `--temporal_agg`:

```bash
python3 imitate_episodes.py \
  --task_name sim_transfer_cube_scripted \
  --ckpt_dir ../ckpt/transfer_cube \
  --policy_class ACT \
  --kl_weight 10 --chunk_size 100 --hidden_dim 512 \
  --batch_size 8 --dim_feedforward 3200 \
  --num_epochs 2000 --lr 1e-5 --seed 0 \
  --eval --temporal_agg
```

The blend is in `eval_bc`. Predictions that already cover the current time are ordered from oldest to newest. `j = 0` is the oldest one:

```
w_j = exp(-0.01 * j) / sum_k exp(-0.01 * k)
```

`k = 0.01` decays slowly. Once 100 predictions fill the window, the oldest weight is about 2.7 times the newest. Temporal aggregation is evaluation-only. The training loss does not include it.

Before the action is sent, `dataset_stats.pkl` multiplies by the standard deviation and adds the mean. The environment receives a 14-dimensional absolute joint target.

---

## 原文章 | Original article

Tony Z. Zhao, Vikash Kumar, Sergey Levine, and Chelsea Finn. Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware. Robotics: Science and Systems (RSS), 2023.

arXiv: [https://arxiv.org/abs/2304.13705](https://arxiv.org/abs/2304.13705)

项目页面 | Project page: [https://tonyzhaozh.github.io/aloha/](https://tonyzhaozh.github.io/aloha/)

上游代码 | Upstream code: [https://github.com/tonyzhaozh/act](https://github.com/tonyzhaozh/act)

本实现用到的两篇前作：

Nicolas Carion, Francisco Massa, Gabriel Synnaeve, Nicolas Usunier, Alexander Kirillov, and Sergey Zagoruyko. End-to-End Object Detection with Transformers. European Conference on Computer Vision (ECCV), 2020.

arXiv: [https://arxiv.org/abs/2005.12872](https://arxiv.org/abs/2005.12872)

Kingma, D. P., and Welling, M. Auto-Encoding Variational Bayes. International Conference on Learning Representations (ICLR), 2014.

arXiv: [https://arxiv.org/abs/1312.6114](https://arxiv.org/abs/1312.6114)
