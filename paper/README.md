# π-ProQuant 论文写作

正文入口为 [main.tex](main.tex)，补充材料入口为 [supplement/supplement.tex](supplement/supplement.tex)。参考文献直接写在正文的 thebibliography 环境中。OUP 模板说明见 [README](README)，原始模板清单见 [manifest.txt](manifest.txt)。

## 编译

进入本目录后运行以下命令。需要 Tectonic，首次编译会下载所需宏包。

| 命令 | 用途 |
|---|---|
| `make` | 编译正文与补充材料 |
| `make pdf` | 生成 `build/main.pdf` |
| `make supplement` | 生成 `supplement/supplement.pdf` |
| `make offline` | 从本机宏包缓存编译两份文档 |
| `make overleaf` | 用 Python 3.9 或更新版本生成 `submission/Pi-ProQuant-Overleaf.zip` |

Overleaf 使用 XeLaTeX。压缩包根目录的 `main.tex` 和 `supplement.tex` 分别编译。投稿前检查 [submission-details.tex](submission-details.tex) 中的通讯邮箱、存档链接、资助和利益冲突信息，以及两份文档的作者信息。

## 图件与数据

- `manuscript_figures/fig1_workflow.jpg` 是原始流程图。正文图 2–6 使用 `manuscript_figures/publication/`，补图 S1–S5 使用 `supplement/figures/`。
- 已附排版需要的图件，编译无需 Python 绘图库。重绘时在独立环境运行 `python3 -m pip install -r plots/requirements.txt` 和 `python3 plots/draw.py`。脚本从 `plots/source/` 读取数据并写入 `plots/PDF/` 等目录，便于核对后再替换论文图件。
- 部分历史数据来自原图坐标。图 4d、6a 使用原散点图层。图 4a、4b 的差值为近似值。重绘不等于独立复现实验。
- 投稿信、编译输出、历史版本和本地分析中间文件不随论文源码发布。
