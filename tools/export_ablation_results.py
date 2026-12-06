"""Export a local, black-and-white comparison with all reference/generated reports."""
import csv
import html
import json
from pathlib import Path

from report_pipeline.data import local_path, read_json
from tools.localizer_report_ablation import TAG, BRANCHES


NAMES = {"uniform_raw": "均匀选片＋原图", "localized_raw": "异常选片＋原图", "localized_adm": "异常选片＋ADM"}
DOMAINS = {"all": "全部", "glioma": "胶质瘤", "meningioma": "脑膜瘤", "brain metastasis": "脑转移瘤",
           "ischemic stroke": "缺血性卒中", "white matter hyperintensity": "白质高信号"}


def main():
    directory = local_path(f"results/{TAG}")
    result = read_json(directory / "comparison.json")
    examples = [json.loads(s) for s in (directory / "report_comparisons.jsonl").read_text(encoding="utf-8").splitlines()]
    keys = [f"BLEU-{n}" for n in range(1, 5)] + ["ROUGE-L"]
    with (directory / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["版本", "测试域", "例数", *keys])
        for branch in BRANCHES:
            for domain, stats in result["branches"][branch].items():
                writer.writerow([NAMES[branch], DOMAINS[domain], stats["count"], *[f"{100 * stats[k]:.4f}" for k in keys]])
    e = html.escape
    table = ['<table><tr><th>版本</th><th>例数</th>' + ''.join(f'<th>{k}</th>' for k in keys) + '</tr>']
    for branch in BRANCHES:
        s = result["branches"][branch]["all"]
        table.append(f'<tr><th>{NAMES[branch]}</th><td>{s["count"]}</td>' + ''.join(f'<td>{100*s[k]:.2f}</td>' for k in keys) + '</tr>')
    table.append('</table>')
    domains = ['<table><tr><th>测试域</th><th>例数</th>' + ''.join(f'<th>{NAMES[b]}<br>BLEU-4 / ROUGE-L</th>' for b in BRANCHES) + '</tr>']
    for domain in DOMAINS:
        if domain == 'all':
            continue
        s = result['branches'][BRANCHES[0]][domain]
        domains.append(f'<tr><th>{DOMAINS[domain]}</th><td>{s["count"]}</td>' + ''.join(
            f'<td>{100*result["branches"][b][domain]["BLEU-4"]:.2f} / {100*result["branches"][b][domain]["ROUGE-L"]:.2f}</td>' for b in BRANCHES) + '</tr>')
    domains.append('</table>')
    reports = []
    for row in examples:
        reports.append(f'<details><summary>{e(row["case_id"])} · {DOMAINS[row["domain"]]}</summary><table class="reports"><tr><th>参考报告</th>' + ''.join(f'<th>{NAMES[b]}</th>' for b in BRANCHES) + '</tr><tr>' + ''.join(
            '<td><pre>' + e(row[k]) + '</pre></td>' for k in ('reference', *BRANCHES)) + '</tr></table></details>')
    audit = read_json(directory / 'selection_coverage.json')
    coverage = audit['groups']['all']
    text = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>异常检测对报告生成的贡献消融</title>
<style>body{{font-family:SimSun,'宋体',serif;margin:30px;line-height:1.65;color:#000;background:#fff}}h1,h2,h3{{font-family:inherit}}table{{border-collapse:collapse;width:100%;margin:15px 0}}th,td{{border:1px solid #000;padding:8px;text-align:left;background:transparent}}pre{{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere;margin:0}}.reports{{table-layout:fixed}}.reports td{{vertical-align:top}}summary{{cursor:pointer;padding:8px 0}}small{{font-size:14px}}</style>
<h1>异常检测对报告生成的贡献消融</h1><p>2026-11-22；五域脑 MRI：702 训练、94 验证、199 测试。所有指标按 0–100 展示。</p>
<p>三组独立从相同 BioMistral 基础权重与随机种子 0 出发，先训练投影器两轮，再联合训练投影器与 QLoRA 最多三轮，按验证损失选模。定位器、DINOv2、BiomedCLIP 冻结。每例三个切片位置，保留原有序列；生成上限 256 tokens，采用相同贪心解码设置。</p>
<p>均匀原图选择有效切片范围的 25%、50%、75% 位置。两个异常选片版本使用完全相同的切片、位置编码与语义分数，仅 DINOv2 输入是否增强不同。旧的迁移训练结果不作为本轮匹配对照。</p>
<h2>整体报告指标</h2>{''.join(table)}<h2>各域报告指标</h2>{''.join(domains)}
<h2>选片覆盖检查</h2><p>199 例中有 198 例病灶掩膜非空，另 1 例空掩膜保留参加报告评测。至少选中一张病灶切片：均匀选片 {coverage['uniform_raw']['cases_with_any_lesion_slice']}/198，异常选片 {coverage['localized_raw']['cases_with_any_lesion_slice']}/198。三张切片包含的病灶体素占整例病灶体素的平均比例，分别为 {100*coverage['uniform_raw']['mean_fraction_total_lesion_voxels']:.2f}% 与 {100*coverage['localized_raw']['mean_fraction_total_lesion_voxels']:.2f}%。该比例只衡量选片覆盖，不是像素分割准确率。</p>
<h2>解释边界</h2><p>本轮为单一训练种子的消融。comparison.json 同时提供配对病例 bootstrap 的 ROUGE-L 差异区间，但不衡量训练种子变动或患者聚类不确定性。侧别、部位与疾病词统计仅为文本提及检查，未做临床专家裁定或完整否定识别。白质高信号测试集仅 7 例。</p>
<h2>199 例完整参考／生成对照</h2><p>按固定测试清单顺序列出全部病例，点击病例编号展开。</p>{''.join(reports)}</html>'''
    path = directory / '异常检测贡献消融.html'
    path.write_text(text, encoding='utf-8')
    print(path)


if __name__ == '__main__':
    main()
