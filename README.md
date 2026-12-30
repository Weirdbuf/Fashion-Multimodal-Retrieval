# 服饰多模态检索

本仓库包含两项服饰检索方法，分别用于服饰组合式图像检索和服饰图文双向检索。

## CrossPath 服饰组合式图像检索

CrossPath 根据参考图像和描述期望变化的修改文本检索目标服饰。该方法将两个冻结基础模型的查询编码器分别与两个图库编码器配对，利用不同检索路径的相似度得分。

### 方法

1. **提取并对齐特征。** 分别使用两个基础模型编码组合查询和图库图像，再对齐两套特征的查询标识和图库标识。
2. **融合跨模型得分。** 计算两条原始路径 $S_{00}$、$S_{11}$ 和两条跨模型路径 $S_{01}$、$S_{10}$。对两条跨模型路径的得分取平均，得到 $X = (S_{01} + S_{10}) / 2$。
3. **对候选图像排序。** FashionIQ 直接使用 $X$ 得出的固定排序，并从候选集合中排除参考图像。对于 FashionGen，在排序空间中分别从 $X$ 向两条原始路径插值，共得到 17 种候选排序策略。两层评分网络评估候选图像进入或离开前 1、前 5 和前 10 名的变化，为每条查询选择一种排序策略。

### 代码与资源

| 目录 | 内容 |
|---|---|
| [models/](CrossPath-Fashion-Retrieval/models/) | 相似度计算、候选排序与边界评分 |
| [scripts/](CrossPath-Fashion-Retrieval/scripts/) | 特征提取适配、评分网络训练、推理与评估 |
| [configs/](CrossPath-Fashion-Retrieval/configs/) | FashionGen 和 FashionIQ 实验配置以及评分网络权重清单 |
| [utils/](CrossPath-Fashion-Retrieval/utils/) | 特征和模型检查点加载 |
| [examples/](CrossPath-Fashion-Retrieval/examples/) 和 [tests/](CrossPath-Fashion-Retrieval/tests/) | 合成数据示例与单元测试 |

核心依赖见 [requirements.txt](CrossPath-Fashion-Retrieval/requirements.txt)。特征提取使用相应基础模型项目的运行环境，适配脚本依赖见 [requirements-adapters.txt](CrossPath-Fashion-Retrieval/requirements-adapters.txt)。

### 常用命令

从仓库根目录进入 CrossPath 子目录。示例使用合成特征，FashionGen 推理需要预先提取的特征及本项目提供的评分网络权重。

```bash
cd CrossPath-Fashion-Retrieval
python -m pip install -r requirements.txt
python -m examples.synthetic_demo
python -m scripts.infer --dataset fashiongen --embedding-dir data/evaluation_embeddings --gate-dir weights --query-index 0
```

### 数据集

- **FashionGen** 使用 [FashionGen 图像](https://huggingface.co/datasets/hieupth/fashiongen/tree/main)和 [FashionMV 组合查询标注](https://huggingface.co/datasets/yuandaxia/FashionMV)。
- **FashionIQ** 使用 [FashionIQ 数据集及数据划分信息](https://github.com/XiaoxiaoGuo/fashion-iq)。

### 评分网络权重

FashionGen 的排序评分网络权重位于 [weights/](CrossPath-Fashion-Retrieval/weights/)。

- [隐藏层宽度为 128 的评分网络](CrossPath-Fashion-Retrieval/weights/gate_width128.pt?raw=true)
- [隐藏层宽度为 256 的评分网络](CrossPath-Fashion-Retrieval/weights/gate_width256.pt?raw=true)
- [选用的评分网络配置](CrossPath-Fashion-Retrieval/weights/gate_config.json)与 [SHA-256 校验值](CrossPath-Fashion-Retrieval/weights/SHA256SUMS)

特征提取适配脚本使用 FashionMV / ProCIR、DQU-CIR 和 MCoT-MVS。 [FashionMV / ProCIR](https://github.com/yuandaxia2001/FashionMV) · [DQU-CIR](https://github.com/iLearn-Lab/SIGIR24-DQU-CIR)

## 多层视觉特征融合的服饰图文匹配

该方法在 FashionSAP 基础上扩展，用于服饰图像与商品描述的双向检索。模型结合全局图文对齐与服饰局部区域和文本词元之间的细粒度交互。

### 方法

ViT 不同层级的视觉特征通过交叉注意力与文本词元交互，文本引导门控对各层交互结果进行融合。训练阶段将融合特征用于图文匹配，并引入区域增强对齐目标。检索阶段基于归一化后的图像全局特征和文本全局特征对候选样本排序。

### 数据集

- **FashionGen** 用于训练和评估基于 FashionSAP 的双向检索模型。图像与商品描述配对的训练集和验证集 HDF5 文件可从 [FashionGen 社区镜像](https://huggingface.co/datasets/hieupth/fashiongen/tree/main) 下载。
- **DeepFashion-MultiModal** 用于比较不同视觉层级组合在全库检索（Full）中的表现。实验采用 CLIP ViT-B/16 作为基础模型。图像和文本描述可从[官方项目下载页](https://github.com/yumingj/DeepFashion-MultiModal#download-links)获取，使用时请遵守[数据集许可](https://github.com/yumingj/DeepFashion-MultiModal/blob/main/LICENSE)。

DeepFashion-MultiModal 实验采用自定义划分。剔除空描述后，将服饰 ID 相同或文本描述在转为小写并合并多余空格后相同的样本划入同一组，再按组划分训练集、验证集和测试集，分别包含 33,092、5,530 和 3,915 张图像。图搜文时，每张测试图像在 3,850 条去重描述中检索。文搜图时，每条描述在全部 3,915 张测试图像中检索，任一对应图像进入前 K 名即计为命中。

### FashionGen 实验流程

1. **准备数据。** 从 FashionGen HDF5 文件构建商品和图像元数据。
2. **训练匹配模型。** 初始化编码器，使用匹配和对齐目标训练模型。
3. **评估检索结果。** 分别对图搜文和文搜图的候选样本排序，报告 Recall@1、Recall@5 和 Recall@10。

模型代码位于 [models/](Fashion-Multilevel-Image-Text-Matching/models/)，数据准备和实验入口位于 [scripts/](Fashion-Multilevel-Image-Text-Matching/scripts/)，配置位于 [configs/](Fashion-Multilevel-Image-Text-Matching/configs/)。

### FashionGen 常用命令

从仓库根目录进入图文匹配子目录，将示例中的验证集和权重路径替换为本地路径。

```bash
cd Fashion-Multilevel-Image-Text-Matching
python -m pip install -r requirements.txt
python -m scripts.prepare_data --data-root data/validation --split validation
python -m scripts.evaluate --config configs/fashion_retrieval.yaml --checkpoint weights/checkpoint_best.pth --val-data-root data/validation --protocol fashionsap
```
