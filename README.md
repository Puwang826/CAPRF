# CAPRF

**A Context-Aware POI Representation Framework for Parcel-Level Land-Use Classification**

[English](#english) · [中文](#中文) · [Model](caprf/model.py) · [Training](caprf/train.py) · [Config](examples/config.json)

## English

This repository provides the PyTorch training and validation code for **CAPRF**.

[Overview](#overview) · [Changzhou dataset](#changzhou-dataset) · [Usage](#usage) · [Results](#results)

### Overview

This study proposes a context-aware POI representation and multimodal fusion framework (CAPRF) for parcel-level land-use classification, as illustrated in Fig. 1. First, spatial context modeling encodes high-resolution remote sensing imagery and spectral–temporal metrics (STM) to obtain parcel-level representations and generate conditional queries. Next, hybrid-query POI representation encodes POI category semantics and count information and combines the conditional queries with learnable global queries to selectively aggregate POI information through cross-attention. Finally, a Transformer integrates the resulting POI latent representations with the visual and STM embeddings to construct joint parcel-level representations for land-use classification.

[![CAPRF architecture showing the image, numeric and POI branches and the fusion Transformer](assets/caprf.png)](assets/caprf.png)

*Fig. 1. Architecture of CAPRF for parcel-level land-use classification.*

#### Context-aware POI representation

[![Conditional and global queries attend to POI categories and produce a fixed set of representations for fusion](assets/context-aware-poi.png)](assets/context-aware-poi.png)

The [context-aware POI representation module](caprf/cross_attention.py) is the core of CAPRF. It combines **conditional queries** generated from each parcel’s imagery and STM with **learnable global queries** shared across parcels. Together, these queries guide cross-attention to weight and aggregate POI information according to each parcel’s spatial context. The same POI category can therefore receive different weights across parcels.

### Changzhou dataset

Our study area covers parts of Wujin, Xinbei, Tianning and Zhonglou districts in Changzhou, Jiangsu, China. It includes urban areas, farmland and natural landscapes.

[![Location of Changzhou in Jiangsu and the study area outlined in red on satellite imagery](assets/changzhou-study-area.png)](assets/changzhou-study-area.png)

We used polygons from the land-use change survey to delineate **46,112 parcels** and grouped their land-use labels into **16 classes**. We split the parcels into training and validation sets in a 9:1 ratio, stratified by class.

For each parcel, we linked three sources of data from 2024.

- **High-resolution remote sensing imagery** captures the spatial layout of buildings and other surface features.
- **POI categories and counts** describe the types of facilities on the parcel and how many of each are present.
- **Sentinel-2 time series** provide 13 spectral–temporal metrics that describe vegetation, water, bare soil and built-up surfaces over the year.

**The Changzhou dataset is not publicly available because it contains sensitive information.**

<details>
<summary>Feature order for the 13 STM values in the Changzhou experiment</summary>

We stored these values in `stm` in the order below. With `stm_dim=24`, the loader appends 11 zeros.

| Positions | Features |
| --- | --- |
| 1–5 | `s2_ndvi_p25`, `s2_ndvi_p50`, `s2_ndvi_p75`, `s2_ndvi_std`, `s2_ndvi_amp` |
| 6–7 | `s2_ndre_p50`, `s2_ndre_amp` |
| 8–9 | `s2_mndwi_p50`, `s2_mndwi_amp` |
| 10–11 | `s2_bsi_p50`, `s2_bsi_amp` |
| 12–13 | `s2_ndbi_p50`, `s2_ndbi_amp` |

The suffixes denote percentiles (`p25`, `p50`, `p75`), standard deviation (`std`) and amplitude (`amp`).

</details>

### Usage

#### Installation

Use Python 3.10+ with compatible builds of PyTorch and torchvision. Install CAPRF from the repository root.

```bash
python -m pip install -e .
```

The [training config](examples/config.json) loads [Chinese BERT](https://huggingface.co/google-bert/bert-base-chinese) and [SigLIP SO400M/14](https://huggingface.co/google/siglip-so400m-patch14-384) from local directories. Include the tokenizer with BERT and the image processor with SigLIP.

```text
pretrained/
├── bert-base-chinese/
└── siglip-so400m-patch14-384/
```

For online loading, set `bert_name` to `google-bert/bert-base-chinese`, `siglip_name` to `google/siglip-so400m-patch14-384` and both `hf_offline` and `hf_local_files_only` to `false`.

#### Data preparation

Match each parcel image to its POI counts, numeric features and land-use label. Split the parcels into training and validation sets. Store one JSON object per line in UTF-8.

```text
data/
├── images/
│   └── 42.tif
├── train.jsonl
└── val.jsonl
```

Use the `stm` field for **any 1–24 numeric features** relevant to your task. In this example, the three values represent building coverage, vegetation cover and mean building height in metres.

```json
{"id":42,"image_path":"42.tif","poi":"餐馆-8;办公楼-5","stm":[0.38,0.21,15.6],"label":"商业用地"}
```

| Field | Description |
| --- | --- |
| `id` | Unique integer parcel ID. |
| `image_path` | Image path relative to `images_root`. The loader converts the image to RGB. |
| `poi` | POI categories and counts in `name-count` pairs separated by semicolons. Use `""` for parcels without POIs. |
| `stm` | An ordered array of finite numbers. The default input width is 24. |
| `label` | Land-use class name. Include each validation class in the training set. |

Keep the feature definitions, units and order consistent across splits. With `stm_dim=24`, the [data loader](caprf/dataset.py) pads the example with 21 trailing zeros. A 24-hour population profile fills all 24 positions. The loader also accepts a JSON-encoded vector in `pop`.

#### Training

Set `train_jsonl`, `val_jsonl` and `images_root` in [examples/config.json](examples/config.json). Relative paths resolve from the configuration file. Run the following command from the repository root.

```bash
python -m caprf.train --config examples/config.json
```

The Changzhou experiment used one NVIDIA A100 (40 GB), 24 epochs, batch size 12 and seed 42. The default objective combines [Balanced Softmax](caprf/losses.py) with a query diversity loss weighted by 0.01. AdamW uses a base learning rate of `5e-5` and `1e-4` for [BERT LoRA adapters](caprf/lora.py).

Validation runs after each epoch. In `runs/train/`, `metrics.jsonl` records validation loss and accuracy. The checkpoint with the highest accuracy is saved as `checkpoints/best.pt`. Keep `label_map.json` with the checkpoint to map class IDs back to labels.

<details>
<summary>Resume training or use multiple GPUs</summary>

Resume from the last completed epoch with the same data and feature order.

```bash
python -m caprf.train --config examples/config.json --resume runs/train/checkpoints/last.pt
```

For two GPUs, the configured batch size applies to each process.

```bash
torchrun --nproc_per_node=2 -m caprf.train --config examples/config.json --out-dir runs/two-gpu
```

</details>

### Results

CAPRF achieved an **overall accuracy of 79.80%** on the Changzhou validation set.

[![Recall for each of the 16 land-use classes for CAPRF, LandGPT, ResNet50 and Swin Transformer](assets/class-wise-recall.png)](assets/class-wise-recall.png)

*Each axis of the radar chart shows recall for one of the 16 land-use classes. The legend reports overall accuracy.*

We selected two vision-based models, ResNet50 (He et al., 2016) and Swin Transformer (Liu et al., 2021), and one multimodal model, LandGPT (Zhu et al., 2025), as baselines. To ensure a fair comparison, all four models were evaluated using the same dataset split. LandGPT was fine-tuned from the pretrained LandGPT-8B model using the training set described above, whereas the other models underwent full training.

Code released under the [MIT License](LICENSE).

---

## 中文

**面向地块尺度土地利用分类的上下文感知 POI 表征框架**

本仓库提供 CAPRF 的 PyTorch 训练与验证代码。

[方法概览](#方法概览) · [常州数据集](#常州数据集) · [使用方法](#使用方法) · [实验结果](#实验结果)

### 方法概览

本研究提出了一种面向地块尺度土地利用分类的上下文感知 POI 表征与多模态融合框架（CAPRF），如图 1 所示。首先，空间上下文建模模块对高分辨率遥感影像和光谱时序指标（STM）进行编码，获得地块级表征并生成条件查询。随后，混合查询引导的 POI 表征模块对 POI 的类别语义和数量信息进行编码，将条件查询与可学习的全局查询相结合，通过交叉注意力选择性地聚合 POI 信息。最后，Transformer 将得到的 POI 潜在表征与视觉嵌入和 STM 嵌入融合，构建地块级联合表征，用于土地利用分类。

[![CAPRF 的影像、数值特征和 POI 编码分支及融合分类流程](assets/caprf.png)](assets/caprf.png)

*图 1. 面向地块尺度土地利用分类的 CAPRF 整体架构。*

#### 上下文感知的 POI 表征模块

[![条件查询与全局查询通过交叉注意力汇总 POI 信息，生成固定数量的地块表征](assets/context-aware-poi.png)](assets/context-aware-poi.png)

[上下文感知的 POI 表征模块](caprf/cross_attention.py)是 CAPRF 的核心。该模块将每个地块的遥感影像和 STM 生成的**条件查询**与跨地块共享的**可学习全局查询**相结合，共同引导 POI 表征学习。两类查询通过交叉注意力，根据地块的空间上下文对 POI 信息进行加权聚合，使同一类 POI 在不同地块上可以获得不同的权重。

### 常州数据集

研究区位于江苏省常州市，覆盖武进区、新北区、天宁区和钟楼区的部分区域，包含城镇建成区、农田及自然地表。

[![常州市在江苏省的位置及研究区遥感影像，红线为研究区边界](assets/changzhou-study-area.png)](assets/changzhou-study-area.png)

我们以土地利用变更调查图斑为地块单元，将原有地类归并为 **16 类**，共得到 **46,112 个地块**。按土地利用类别分层抽样，以 9:1 的比例划分训练集和验证集。

每个地块关联三类 2024 年的数据。

- **高分辨率遥感影像**反映建筑物及其他地表要素的空间布局。
- **POI 分类计数**记录地块内的设施类型及各类设施的数量。
- **Sentinel-2 时序影像**用于提取 13 项光谱时序指标，描述植被、水体、裸土和建成地表的年内变化。

**常州数据集包含敏感信息，不对外公开。**

<details>
<summary>常州实验中 13 项光谱时序指标的排列顺序</summary>

常州实验按下表顺序将 13 项指标写入 `stm`。当 `stm_dim=24` 时，程序在向量末尾补 11 个零。

| 位置 | 特征顺序 |
| --- | --- |
| 1–5 | `s2_ndvi_p25`、`s2_ndvi_p50`、`s2_ndvi_p75`、`s2_ndvi_std`、`s2_ndvi_amp` |
| 6–7 | `s2_ndre_p50`、`s2_ndre_amp` |
| 8–9 | `s2_mndwi_p50`、`s2_mndwi_amp` |
| 10–11 | `s2_bsi_p50`、`s2_bsi_amp` |
| 12–13 | `s2_ndbi_p50`、`s2_ndbi_amp` |

后缀 `p25`、`p50` 和 `p75` 表示分位数，`std` 表示标准差，`amp` 表示振幅。

</details>

### 使用方法

#### 安装

使用 Python 3.10 或更高版本，安装与设备匹配的 PyTorch 和 torchvision，然后在仓库根目录安装 CAPRF。

```bash
python -m pip install -e .
```

[训练配置](examples/config.json)默认从本地加载[中文 BERT](https://huggingface.co/google-bert/bert-base-chinese) 和 [SigLIP SO400M/14](https://huggingface.co/google/siglip-so400m-patch14-384)。下载模型时，请一并保留 BERT 的分词器和 SigLIP 的图像处理器。

```text
pretrained/
├── bert-base-chinese/
└── siglip-so400m-patch14-384/
```

如需联网加载，将 `bert_name` 和 `siglip_name` 分别设为 `google-bert/bert-base-chinese` 和 `google/siglip-so400m-patch14-384`，并将 `hf_offline` 和 `hf_local_files_only` 均设为 `false`。

#### 数据准备

按地块编号关联遥感影像、POI 分类计数、数值特征和土地利用标签。将地块划分为训练集和验证集，分别保存为 UTF-8 编码的 JSONL 文件，每行一个地块。

```text
data/
├── images/
│   └── 42.tif
├── train.jsonl
└── val.jsonl
```

`stm` 可填写适合研究任务的**任意 1–24 维数值向量**。下例用 3 个特征演示一条记录的写法，依次为建筑覆盖率、植被覆盖率和平均建筑高度（米）。

```json
{"id":42,"image_path":"42.tif","poi":"餐馆-8;办公楼-5","stm":[0.38,0.21,15.6],"label":"商业用地"}
```

| 字段 | 含义 |
| --- | --- |
| `id` | 唯一的整数地块编号。 |
| `image_path` | 相对 `images_root` 的影像路径，读取时转为 RGB。 |
| `poi` | 按“类别名称-数量”组织，各项用英文分号分隔。无 POI 时填 `""`。 |
| `stm` | 按固定顺序排列的有限数值数组，默认输入宽度为 24。 |
| `label` | 土地利用类别名称。验证集中的每个类别都应有训练样本。 |

训练集和验证集中的特征定义、单位和顺序应保持一致。使用默认配置 `stm_dim=24` 时，[数据读取程序](caprf/dataset.py)会在上例的 3 个数值后补 21 个零。若选用一天内逐小时的人口数，则可直接填满 24 位。程序也支持读取 `pop` 字段中以 JSON 字符串保存的向量。

#### 训练

在 [examples/config.json](examples/config.json) 中设置 `train_jsonl`、`val_jsonl` 和 `images_root`。相对路径以配置文件所在目录为起点。配置完成后，在仓库根目录启动训练。

```bash
python -m caprf.train --config examples/config.json
```

常州实验使用一张 NVIDIA A100（40 GB），训练 24 轮，批量大小为 12，随机种子为 42。默认训练目标由 [Balanced Softmax](caprf/losses.py) 和权重为 0.01 的查询多样性损失组成。AdamW 的基础学习率为 `5e-5`，[BERT 的 LoRA 适配器](caprf/lora.py)使用 `1e-4` 的学习率。

程序每轮结束后验证一次，在 `runs/train/` 下的 `metrics.jsonl` 中记录验证损失和准确率。验证准确率最高的模型保存为 `checkpoints/best.pt`。同次训练生成的 `label_map.json` 用于将类别编号还原为类别名称。

<details>
<summary>断点续训与多卡训练</summary>

保持数据划分和特征顺序一致，从上一轮结束处继续训练。

```bash
python -m caprf.train --config examples/config.json --resume runs/train/checkpoints/last.pt
```

双卡训练时，配置中的批量大小按每个进程计算。

```bash
torchrun --nproc_per_node=2 -m caprf.train --config examples/config.json --out-dir runs/two-gpu
```

</details>

### 实验结果

CAPRF 在常州验证集上的**总体准确率为 79.80%**。

[![CAPRF、LandGPT、ResNet50 和 Swin Transformer 在 16 类土地利用上的召回率对比](assets/class-wise-recall.png)](assets/class-wise-recall.png)

*雷达图的 16 条轴分别表示 16 类用地的召回率，图例中的百分比表示总体准确率。*

本研究选取两个视觉模型 ResNet50（He et al., 2016）和 Swin Transformer（Liu et al., 2021），以及一个多模态模型 LandGPT（Zhu et al., 2025）作为基线模型。为保证比较的公平性，四个模型均采用相同的训练集和验证集划分。LandGPT 基于预训练模型 LandGPT-8B 在上述训练集上进行微调，其余三个模型均进行完整训练。

源代码采用 [MIT 许可证](LICENSE)。

