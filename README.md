# 异常检测、零样本分类与报告生成

本项目处理四序列脑MRI和胸腺瘤CT。核心模块为 BiomedCLIP 零样本语义、DINOv2 视觉编码，以及 BioMistral-7B＋QLoRA 报告解码。

![完整链路设计](assets/完整链路设计_BiomedCLIP_DINOv2_BioMistral.png)

## 目录与链路

```text
原始NIfTI病例
  └─ 自有BiomedCLIP病灶头＋前景头 → 预测热图 → Top-k选层
       ├─ ADM灰度增强 → 冻结DINOv2 → 局部视觉tokens＋序列/位置编码
       └─ 同层原图 → 冻结BiomedCLIP图文编码 → 正负概念对比得分＋概念原型
                                  ↓
                 可训练视觉投影器＋语义投影器
                                  ↓
                  BioMistral-7B＋NF4 QLoRA
                                  ↓
                         Findings＋Impression
```

MRI默认Top-3层，每层四序列，每张图池化成3×3局部patch特征，共108个768维视觉tokens。MRI语义词表含13个概念。视觉、语义经1024维投影瓶颈映射到BioMistral的4096维后拼接；MRI证据前缀为121×4096，CT单序列为40×4096，均不含指令和报告文本。

ADM沿用原工程公式 `I_adm = I × [gamma + (1-gamma) × A]`，低异常分数或平坦热图回退原图。选层仅使用预测热图，缓存阶段不读取病灶标注或参考报告。分类采用各概念的正负文本对比，支持多标签，其得分未校准，不能解释为临床概率。

项目内包含 `lesion_detector/`、`tools/`、`report_pipeline/`、`configs/`、`tests/`。数据、缓存及输出按项目根目录定位，BioMistral权重可配置为外部磁盘的绝对路径。原异常定位训练、评测、单图预测入口分别是 `train.py`、`evaluate.py`、`predict.py`，说明见 `README_detector.md`。

## 环境和权重

Python 3.10或以上，先安装匹配GPU的PyTorch和torchvision，再安装依赖。

```powershell
conda activate torch-gpu1
$env:PYTHONUTF8="1"
python -m pip install -r requirements-report.txt
python -m report_pipeline download --model dinov2
python -m report_pipeline download --model biomistral --output-dir "E:\暂存\模型权重\BioMistral-7B"
```

BiomedCLIP和DINOv2权重位于项目内。`configs/report_biomistral.json` 的 `language_model_dir` 当前指向 `E:/暂存/模型权重/BioMistral-7B`。迁移时修改这一项即可，也可以使用相对路径 `weights/biomistral`。

```text
weights/
  biomedclip/      open_clip_config.json, open_clip_pytorch_model.bin
  biomedbert/      config.json, vocab.txt, tokenizer_config.json
  dinov2/         facebook/dinov2-base 的 Transformers 权重与处理器
  biomistral/     可选的项目内BioMistral存放位置，当前使用E盘配置
  localizer_mri/  checkpoint_selected.pt及训练来源记录
  localizer_ct/   完成ct_full协议定位训练后放入checkpoint_selected.pt
```

`download --model all` 可以补齐项目内全部公开基座。单模型下载可以通过 `--output-dir` 指定绝对路径，完成后核对文件大小和LFS权重SHA256。BiomedCLIP文本编码器仅用本地BiomedBERT结构和tokenizer，参数从BiomedCLIP联合权重加载。运行缓存、训练和生成时开启离线模式。

QLoRA使用NF4、double quant、BF16计算。LoRA覆盖Mistral注意力层的 `q/k/v/o_proj` 和MLP的 `gate/up/down_proj`，默认 `r=8`、dropout 0.1。视觉/语义投影器和LoRA分别使用 `1e-4` 与 `2e-5` 学习率。完整7B训练建议使用4090 24GB或更大显存，从batch=1、累积16起步；本机8GB仅适合微型模型与接线测试，真实峰值显存仍需实测。

## 数据导入

导入命令把影像复制到本目录，此后执行均使用本地清单。导入器保留参考报告原文。

```powershell
python -m report_pipeline import-radgenome --source "原始BraTS_GLI目录" --output data/radgenome
```

脑MRI的本地清单为 `data/radgenome/cases.jsonl`，每例四序列，按患者分组检查划分。

胸腺瘤CT使用同一病例清单结构，先准备一个源JSONL，每行如下。`report`可以包含Findings和Impression，路径相对源清单，`patient_id`用于阻止同一患者跨集合。

```json
{"case_id":"ct_001","patient_id":"patient_001","split":"train","modality":"CT","volumes":{"ct":"images/ct_001-origin.nii.gz"},"report":"Findings: ...\nImpression: ..."}
```

```powershell
python -m report_pipeline import-cases --source "源病例清单.jsonl" --output data/thymoma
```

CT导入后使用 `data/thymoma/cases.jsonl` 和 `configs/evidence_ct.json`。当前提供的定位权重是MRI FLAIR K=32模型。胸腺瘤CT需要使用本项目的定位训练入口训练CT权重，预处理设为 `ct_full`，随后放入 `weights/localizer_ct/`。MRI空间方向、逐层p1/p99归一化，以及CT软组织窗均复用本项目 `tools/prepare_slices.py`。CT原图使用HU [-160,240]。

BioMistral基于Mistral-7B-Instruct并在PubMed Central医学文本上继续预训练。CT若采用中文报告训练，需要单独验证中文生成效果，或准备经过审校的英文配对报告。当前导入流程不自动翻译报告。

## MRI完整运行命令

首次运行缓存会扫描全体候选层再选Top-k，耗时取决于病例与层数。缓存可以断点重跑，配置、权重和影像哈希变化会被检测。

```powershell
python -m report_pipeline cache --manifest data/radgenome/cases.jsonl --config configs/evidence_mri.json --output caches/mri --device cuda:0
python -m report_pipeline train --manifest data/radgenome/cases.jsonl --config configs/report_biomistral.json --cache caches/mri --stage align --epochs 2 --output runs/mri_align
python -m report_pipeline train --manifest data/radgenome/cases.jsonl --config configs/report_biomistral.json --cache caches/mri --stage joint --epochs 3 --initialize runs/mri_align/best.pt --output runs/mri_joint
python -m report_pipeline generate --manifest data/radgenome/cases.jsonl --split test --cache caches/mri --checkpoint runs/mri_joint/best.pt --max-new-tokens 256 --output results/mri_test.jsonl
python -m report_pipeline evaluate --manifest data/radgenome/cases.jsonl --split test --predictions results/mri_test.jsonl --output results/mri_metrics.json
```

align阶段仅训练投影器和位置/类型参数。joint阶段增加语言模型LoRA。冻结的视觉与语义编码器在缓存阶段执行。报告CE只监督参考报告，Mistral `[INST]` 指令、视觉、语义及padding的labels为-100。配置保守使用2048个token的总上下文，其中包括指令、证据前缀和报告。

断点恢复使用 `--resume runs/mri_joint/last.pt --output runs/mri_joint`，stage、batch-size和accumulation需与保存时一致，epochs表示目标总轮数。`best.pt`用于初始化或生成，`last.pt`包含优化器与随机状态。恢复以epoch为边界。

生成入口不把参考报告交给模型，输出每例完整预测文本。评测提供0到1范围的BLEU-1到4和ROUGE-L，采用英文小写空白分词。临床一致性、CIDEr及医学实体评测尚未接入，不能用文本指标替代医学正确性评价。

## 当前权重与验证范围

MRI定位权重来自原异常检测工程的BraTS_GLI K=32实验。缓存会输出 `localizer_exposure.json`，列出已有定位器训练与选模对报告划分的重叠。现有230病例清单核对结果为定位支持患者32例全部在报告train，定位验证患者16例全部在报告val，报告test与这两组均无重叠。更换定位权重或清单后应再次核对，test若进入定位训练或选模，需要调整划分或重训定位器。

项目代码包含真实预训练加载接口。小型Mistral＋真实PEFT LoRA的测试只验证接线、损失、梯度、保存和生成机制，不能代表BioMistral-7B已完成医学报告训练。实际验证记录见 `VALIDATION.md`。

```powershell
python -m unittest discover -s tests -v
python -m tools.smoke_biomistral
```

真实BioMistral冒烟使用现有MRI缓存和32-token短目标，仅用于确认7B NF4加载、证据前缀及LoRA反向。它不是正式训练，也不产生可评价的医学报告。

## 模型来源与许可

- DINOv2标准代码和权重，Apache-2.0，https://github.com/facebookresearch/dinov2
- BiomedCLIP，MIT，https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224
- BioMistral-7B，Apache-2.0，https://huggingface.co/BioMistral/BioMistral-7B
- QLoRA由Hugging Face PEFT与bitsandbytes实现，https://huggingface.co/docs/peft/developer_guides/quantization

这几个模型的代码和权重公开，各模型按其自身许可使用。

## 云端三联合训练包

云端版本采用五域报告语言预适配、GLI/MEN/MET三联合视觉对齐和三域联合QLoRA。完整策略见 `CLOUD_TRAINING_STRATEGY.md`，自动入口为 `cloud/verify.sh`、`cloud/smoke.sh` 和 `cloud/train_all.sh`。云端配置全部使用项目相对路径，不依赖本机D盘或E盘。


## 2026-12-06 源码快照

本仓库发布代码、配置、文档和架构图。数据集、患者级清单、参考/生成报告、私有报告审计、训练权重与缓存另行管理，未包含在仓库中。运行前请按上文准备权重和数据并调整路径。

`configs/anatomy_lexicon_v0.1.json` 是候选解剖词表，包含152个预置概念、其中136个有语料匹配记录。只发布聚合词表，不含病例ID或报告原文。该词表尚未验证分割模型支持，也尚未接入报告训练；不能把词面提及当作阳性病灶标注。`tools/build_anatomy_lexicon.py` 用于本地审计，需要自行提供其输入数据。

主要报告实验入口见 `cloud/run_five_domain_report.sh` 和其他消融脚本。脚本需要单独准备相应数据/缓存；源码仓库本身不是完整的训练环境镜像。
