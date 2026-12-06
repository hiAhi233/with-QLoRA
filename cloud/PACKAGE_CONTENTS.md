# 云端包内容与解压

四个主包都以 `MedRRG_Cloud/` 为根目录，必须解压到同一个父目录：

1. `01_code_manifests.tar`：代码、配置、训练策略、病例清单和测试。
2. `02_mri_data.tar`：GLI/MEN/MET共697例四序列MRI。
3. `03_encoder_localizer_weights.tar`：DINOv2、BiomedCLIP、BiomedBERT和三联合定位权重。
4. `04_biomistral7b.tar`：BioMistral-7B完整权重与tokenizer。
5. `05_localizer_experiment_records.tar`：本地三次异常定位实验记录，可选，不参与报告训练。

Linux解压示例：

```bash
sha256sum -c SHA256SUMS.txt
for f in 01_code_manifests.tar 02_mri_data.tar 03_encoder_localizer_weights.tar 04_biomistral7b.tar; do
  tar -xf "$f"
done
cd MedRRG_Cloud
python -m pip install -r requirements-report.txt
bash cloud/verify.sh
bash cloud/smoke.sh
bash cloud/train_all.sh
```

第五个包仅在需要保留实验溯源时解压。正式训练前至少保留45GiB可用磁盘，推荐80GiB。
