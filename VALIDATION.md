# 本机验证记录

更新日期：2026-11-20。

## 已完成的接入

异常定位源码、配置和MRI定位检查点位于本项目内，新增模块不通过 `sys.path` 引用其他工程。DINOv2、BiomedCLIP、BiomedBERT配置和tokenizer从项目的 `weights/` 加载。报告解码器已从BioMedLM/GPT-2替换为BioMistral-7B/Mistral，当前配置为 `configs/report_biomistral.json`。

BioMistral完整权重位于 `E:/暂存/模型权重/BioMistral-7B`，运行配置明确允许这个外部权重目录；代码、数据、缓存和训练输出仍位于本项目。原 `E:/暂存/模型权重/BioMedLM` 未删除，但已不被当前配置和命令引用。

报告链路使用Mistral `[INST] ... [/INST]` 格式。视觉和语义证据token位于用户指令与assistant生成边界之间；参考报告token才计算交叉熵。Mistral主体冻结并采用4-bit NF4 QLoRA，目标层为 `q/k/v/o_proj` 和 `gate/up/down_proj`。默认 `r=8`、dropout 0.1，视觉/语义投影器采用1024维瓶颈后映射到4096维。

脑MRI影像与报告已导入 `data/radgenome`，共230个病例条目，train/val/test为161/23/46。导入器检查患者级划分。每例四个NIfTI序列，推理与特征缓存不读取分割标注。

## 真实预训练特征验证

使用项目内真实MRI定位权重、BiomedCLIP和DINOv2权重，已完成 `BraTS-GLI-00291-000` 的全层定位、预测选层、ADM增强、视觉特征和语义特征计算。

- 选中轴位层为88、92、95，索引对应RAS重定向后的体数据。
- 视觉特征为108×768，来自3层×4序列×9个空间patch。
- 语义原型为13×512，每个概念保留一个正负文本对比分数。
- 文件为 `caches/mri_smoke/BraTS-GLI-00291-000.npz` 和同名JSON。
- 定位支持患者32例均位于报告train，定位选模患者16例均位于报告val；报告test与这两组均无重叠。

概念得分只验证接线，不代表已验证的疾病分类准确率。

## BioMistral权重与真实反向验证

官方 `BioMistral/BioMistral-7B` 固定到revision `9a11e1ffa817c211cbb52ee1fb312dc6b61b40a5`。`pytorch_model.bin` 为14,483,611,465字节，SHA256为 `01a733e7330b8671b5f9a67054a37a899c024ca20630ad6c190dffbf52384b0a`，下载器已与官方LFS记录核对。配置、generation config、tokenizer JSON及SentencePiece模型一并保存。

命令 `python -m tools.smoke_biomistral` 在RTX 5060 Laptop 8GB上加载真实7B NF4模型，并使用上述真实MRI缓存执行一次joint阶段前向和反向：

- 模型类型 `mistral`，隐藏维4096。
- 输入108个视觉token和13个语义token。
- 448个LoRA参数张量获得有限梯度。
- 总可训练参数30,724,608，包含投影器、位置/类型参数和LoRA。
- 32-token短目标下loss为5.6564，峰值已分配显存7.21GiB。

该loss来自人为冒烟文本，没有医学效果含义。8GB已接近上限，只能验证短目标；正式384-token、批量训练仍建议24GB或更大显存。

## 自动化回归

5项报告集成测试已切换为真实Transformers微型Mistral和PEFT LoRA接口，覆盖：

- `[INST]`证据前缀、padding与label遮罩；
- align阶段冻结语言参数，joint阶段LoRA获得梯度；
- 生成时隔离参考报告，视觉特征变化会改变模型前缀；
- ADM回退、增强公式、路径边界和上下文检查；
- 训练一轮、保存优化器、恢复第二轮、best加载生成及BLEU/ROUGE评测；
- CUDA NF4微型Mistral的BF16前向与LoRA反向。

原异常检测模块6项回归测试继续保留。微型模型测试只证明工程机制，真实7B冒烟只证明可加载和可反向，二者都不代表已经完成报告训练。

## 环境

使用已有 `torch-gpu1`。Windows启动命令使用 `python -X utf8`，或先设 `PYTHONUTF8=1`。

- PyTorch 2.12.0.dev20260408+cu128
- Transformers 5.14.1
- PEFT 0.20.0
- bitsandbytes 0.50.2
- rouge-score 0.1.2

## 尚未完成

- 尚未生成三个脑病队列的完整证据缓存。
- 尚未用真实参考报告训练BioMistral QLoRA，也没有测试集报告或最终指标。
- 胸腺瘤CT已提供接口，但病例和报告尚未导入；CT定位检查点仍需确定并验证预处理兼容性。
- 当前评测仅有BLEU-1到4和ROUGE-L，CIDEr、临床实体与临床一致性指标尚未接入。
