# Pi-ProQuant bottom-up 实验结果

## 图 6b 四重复复核

用 PXD002952 的 HYE 肽段强度、已有半合成输入和原差异分析脚本复跑，每条件四次模拟重复。reviewed 参考库下共 136 个基因、306 条异构体记录。

| 设定 | 异构体级 | 基因级 |
| --- | ---: | ---: |
| 零效应 FPR | 1/81，1.23% | 1/35，2.86% |
| 0.10 档 TPR | 3/70，4.29% | 2/35，5.71% |
| 0.25 档 TPR | 19/66，28.79% | 10/33，30.30% |
| 0.50 档 TPR | 46/66，69.70% | 23/33，69.70% |
| 设定 ≥0.25 的 TPR | 65/132，49.24% | 33/66，50.00% |

基因级以基因内任一异构体的 95% 区间排除零为阳性。reviewed 参考库的这些数据里，设定 ≥0.25 与实际绝对变化 ≥0.25 的汇总数相同。完整人类参考库的零效应只有 3 个基因，基因级 FPR 为 0/3。精确二项区间作为描述性区间，同一基因内的异构体可能相关。[汇总表](hye_fig6b.tsv)

## 真实样本与已知剂量对照

- **PXD001819**。下载 wrProteo 发布的 MaxQuant LFQ、Proline 蛋白级输入，按原始文件名关联剂量，避免使用 Proline 工作簿中不同尺度的显示标签。每浓度至少两次正值，以 12,500 amol 为参照。25,000 amol 的绝对 log₂FC 误差中位数为 MaxQuant **0.166**（44 个蛋白）和 Proline **0.138**（47 个蛋白）。50 amol 时为 **4.059**（6 个）和 **4.177**（40 个）。两种方法每档可评估蛋白不同。这是已发表蛋白汇总的剂量基准，尚未从该数据的肽段表重新评估 Pi-ProQuant。[本轮汇总](ups1_control.tsv) · [原始研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC4706616/)
- **CPTAC ccRCC DIA**。在 SEPepQuant 同一批四个样本上，Pi-ProQuant 每样本 1,163–1,255 个入选基因的异构体比例可识别。基因强度为同源肽段的汇总，Pearson r 约为 1.000。单异构体分组可比较的每样本 16–22 个基因，比例 Spearman ρ 为 0.821–0.928。[基因汇总](gene_comparison.tsv) · [比例对照](singleton_comparison.tsv)
- **Jurkat、HCC label-free、HCC TMT**。根据此前同输入输出重算，和 IsoBayes 的共有异构体 Spearman ρ 为 0.798、0.681、0.656，可识别子集为 0.370、0.634、0.612。这些是方法间一致性。HCC label-free 与 SEPepQuant 的基因总量 Pearson r 为 0.899（639 基因），HCC TMT 27 个非参考通道的 Pearson r 中位数为 0.917。[IsoBayes 分层汇总](isobayes_coverage.tsv)

ccRCC 输入来自 SEPepQuant 提交 `1cf5a42453ca14d8b69bd6afdea12c0ca1f64a9f`。UPS1 蛋白表来自 wrProteo 提交 `d4e896a3cf219773894d3e6fc602aa1a01b8e096`。WTC-11 的 PRIDE 目录已定位到肽段及峰面积文件，本轮传输未完成。完整 Jurkat/WTC-11 留一酶切、定稿计划中的五次统一计时、独立区间校准和差异功效扩展仍待完成。本目录仅包含汇总结果。[复现入口](../../../docs/REPRODUCE.md)
