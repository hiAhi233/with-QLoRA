# 医学图像异常定位

独立的二维医学图像异常检测实现。冻结 BiomedCLIP 视觉塔，从三个层级提取 patch 特征，训练病灶头和前景头。在每个视图内相乘后融合，输出异常热力图和二值预测。

## 本机 CMD 快速开始

在本文件夹打开 CMD。用已经装好依赖的 Conda 环境：

~~~cmd
conda activate torch-gpu1
set "PYTHONUTF8=1"
~~~

如果 CMD 里的 Conda 没初始化，可用该环境的 python.exe 完整路径替换以下命令中的 python。新环境先安装适配本机的 PyTorch 和 torchvision，再运行 python -m pip install -r requirements.txt。

默认从本机 Hugging Face 缓存加载固定版本的 BiomedCLIP。缓存为空时可加 --allow-download，或用 --weights 指向公开的 open_clip_pytorch_model.bin。默认设备为 CUDA，单图也可指定 --device cpu。

## 训练、测试和单图演示

示例使用本目录的 BraTS_MET 固定划分。每条命令的 --output 都须是尚不存在的目录。

~~~cmd
python train.py --manifest "data\brats_met\dataset.jsonl" --config "configs\k32.json" --output "runs\met_k32"
python evaluate.py --manifest "data\brats_met\dataset.jsonl" --checkpoint "runs\met_k32\checkpoint_selected.pt" --output "runs\met_k32\test"
python predict.py --image "data\brats_met\slices\test_BraTS-MET-00382-000_z0072.npz" --checkpoint "runs\met_k32\checkpoint_selected.pt" --output "runs\met_k32\demo"
start "" "runs\met_k32\demo\heatmap.png"
~~~

- **喂数据**用 --manifest 指定清单。训练只读取 train 和 val 的像素数据。默认用 16 张阴性＋16 张阳性，全图视图，无额外训练切片。每 300 步以验证集选择权重，选中的步数、融合系数、阈值和保护状态见 selection.json。
- **评测**读取同一清单的 test 行。metrics.json 同时给出仅病灶头和加前景头的结果，包括 Image AUROC、Pixel AUROC、Pixel AP、Micro Dice 和病灶召回。加 --export-maps 可保存所有测试热力图及 maps_index.json。
- **推理**接受 224×224 的标准化灰度图或含 image 的 NPZ。图像预处理与训练数据一致，推理入口不使用病灶或弱前景掩码。输出 prediction.npz 保存连续分数 score 和二值 prediction，heatmap.png 用于展示。

如果已经有检查点，可以单独运行 predict.py，现场无需重训。换数据集时训练、评测的 --manifest 一起换为该数据集清单。已经训练好的权重应配合同一预处理协议使用。

本机已完成 BraTS_MET K=32 验收。现场可用本轮权重直接生成一张图（每次演示换一个新的输出目录）：

~~~cmd
python predict.py --image "data\brats_met\slices\test_BraTS-MET-00382-000_z0072.npz" --checkpoint "runs\brats_met_k32_acceptance\checkpoint_selected.pt" --output "runs\demo_live"
start "" "runs\demo_live\heatmap.png"
~~~

本轮测试结果见 runs/brats_met_k32_acceptance/test/metrics.json。前景头选中的检查点没有通过验证集 Image AUROC 不下降条件，其他保护状态见 selection.json。

## 一次准备，反复复用

每套固定划分一份 dataset.jsonl，每行一个原始二维切片，包含 id、case_id、split、label 和 sample。sample 指向清单目录下的切片 NPZ。case_id 应按患者分组，跨集合重复会被拒绝。train 行本身即支持集。

~~~jsonl
{"id":"met_00382_z0072","case_id":"BraTS-MET-00382","split":"test","label":1,"sample":"slices/met_00382_z0072.npz"}
~~~

NPZ 字段为 image（uint8 灰度）、mask224（二值病灶标注）、roi224（弱前景）及可选 soft224（软面积标签），尺寸均为 224×224。已经划分好的二维数据可用 python -m tools.import_prepared --help 查看一次性旧清单迁移方式。

如果拿到的是原始 3D NIfTI，可用同一个离线工具转换。先固定病例、集合及切片位置，在 source_slices.jsonl 中为每张切片写一行：

~~~jsonl
{"id":"met_00382_z0072","case_id":"BraTS-MET-00382","split":"test","label":1,"z":72,"image_nifti":"images/scan-t2f.nii.gz","lesion_nifti":"images/scan-seg.nii.gz"}
~~~

z 是影像重定向到 RAS 后的轴位零基索引。保留阳性病例的全体病灶标注，包括从中取阴性切片时。转换阶段检查编号对应切片的标签与掩码。

~~~cmd
python -m tools.prepare_slices --source "source_slices.jsonl" --output "data\new_mri" --mode mri_flair --input-profile new_t2flair_axial_p01_p99
~~~

另外支持 ct_full（完整 CT）和 ct_organ_bmad（器官遮罩）。后者需要在每行提供 anatomy_nifti 数组，包含独立器官掩码路径。这个工具按已指定的划分导出，不重新抽样。

本机已有固定清单：

- data/brats_met/dataset.jsonl
- data/brats_gli/dataset.jsonl
- data/abdomenatlas_liver/dataset.jsonl
- data/abdomenatlas_kidney/dataset.jsonl

BraTS_MET 和 BraTS_GLI 的阴性是各自病例中无病灶标注的切片。BraTS_GLI K=32 由既有 RadGenome 病例集合一次性取样，训练、验证和测试分别来自 32、16、32 个病例分组，可复用清单直接训练。肝肾实验清单含按器官遮罩预处理的切片，各自的图像协议和计数见数据目录中的 dataset_info.json。

## 验证

~~~cmd
python -m unittest discover -s tests -v
~~~

实现和默认超参见《异常检测模块_代码编写方案.md》。所有运行代码均在本目录。
