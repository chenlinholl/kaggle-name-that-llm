# Kaggle 比赛 Name That LLM 的项目实践分享

> **如何使用 Transformer 架构做文本分类任务**（16:9 演示 Slides + 单卡 T4 可运行实战 Notebook + 增强数据集）

## 演示课件（Slides · 16:9）

- **在线预览 / 下载 16:9 矢量 PDF（共 13 页，含第 6 页两种拆法展开）**：[`slides/name-llm-transformer-slides.pdf`](https://github.com/hansenz42/kaggle-name-that-llm/blob/main/slides/name-llm-transformer-slides.pdf)
- **单文件交互式 HTML Slides（共 12 页，零外部依赖，支持键盘翻页 / `G` 目录 / `N` 演讲备注 / `F` 全屏）**：[`slides/name-llm-transformer-slides.html`](https://github.com/hansenz42/kaggle-name-that-llm/blob/main/slides/name-llm-transformer-slides.html)
- **一键打包下载（HTML + PDF 离线压缩包）**：[`slides/name-llm-transformer-slides-bundle.zip`](https://github.com/hansenz42/kaggle-name-that-llm/raw/main/slides/name-llm-transformer-slides-bundle.zip)

## 一键在 Google Colab 打开（免费 T4 GPU 即可跑通）

| 版本 | 说明 | 一键打开 |
| :--- | :--- | :--- |
| **学员动手练习版** | 聚焦「隐藏层引出 + 接分类头」，含 **6 处核心架构 TODO 挖空、分步引导与自动自检断言** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hansenz42/kaggle-name-that-llm/blob/main/notebooks/qwen35_4b_split_classifier_exercise.ipynb) |
| **基线参考实现** | 一份可跑通的基线参考实现（并非唯一标准答案），已于 **Google Colab Tesla T4（14.6 GiB）** 用真实 `Qwen/Qwen3.5-4B-Base` 权重 0 报错跑通（峰值显存仅 **6.73 GiB**），附实测输出 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hansenz42/kaggle-name-that-llm/blob/main/notebooks/qwen35_4b_split_classifier_tutorial.ipynb) |

> 打开 Colab 后请在顶部菜单选择：**代码执行程序 → 更改运行时类型 → `T4 GPU`**。  
> **提交说明**：`qwen35_4b_split_classifier_tutorial.ipynb` 仅作**基线参考实现**，鼓励同学们在此基础上结合课件第 11 页的「下一步可行方向」或自己的想法做新的路径与尝试（不限具体方向，如 Attention Pooling、层次化路由头、跨架构底座、对比损失/蒸馏等），最终提交一份包含实验记录与输出的 `.ipynb` 即可。

## 仓库目录结构

```text
kaggle-name-that-llm/
├── slides/
│   ├── name-llm-transformer-slides.pdf            # 16:9 矢量演示文稿 PDF（13 页）
│   ├── name-llm-transformer-slides.html           # 16:9 交互式网页 Slides（12 页，含演讲备注）
│   └── name-llm-transformer-slides-bundle.zip     # HTML + PDF 一键打包下载
├── notebooks/
│   ├── qwen35_4b_split_classifier_exercise.ipynb  # 学员动手练习版（6 处 TODO + 自动自检）
│   └── qwen35_4b_split_classifier_tutorial.ipynb  # 基线参考实现（附 Colab T4 实测输出）
└── data/
    ├── v2.csv                                     # 增强数据集 V2 (R2.2)：18 模型 × 127 题 = 2,286 条
    └── README.md                                  # 增强数据集采集方式、字段说明与 CC-BY-SA-4.0 许可
```

## 如何在 Notebook 中直接加载增强数据集？

Notebook 默认使用零依赖的内置 4 风格微数据集方便 3 分钟快速跑通。若要切换到本仓库的 **18 模型增强数据集（2,286 条）**，只需在 Cell 2 的 `CFG` 中修改一行：

```python
CFG["data_csv"] = "https://raw.githubusercontent.com/hansenz42/kaggle-name-that-llm/main/data/v2.csv"
```

（按 `prompt_id` 自动执行防泄漏切分，单卡 T4 即可跑起完整 18 分类实验；如需使用官方竞赛数据 `train.csv`，请前往 [Kaggle 竞赛主页](https://www.kaggle.com/competitions/name-that-llm) 下载。）

## 后续安排

- **国产算力卡训练平台适配**：当前实战 Notebook 默认已在 Google Colab Tesla T4 上验证跑通；后续计划将训练代码与环境配置更新适配至**国产卡训练平台**（含国产加速卡设备适配、国内模型下载镜像支持及完整跑通示例），方便同学在国内算力环境下直接复现与开展新尝试。

## 参考资料来源

- **前 24 层截断与多中间层思路参考（Two-Stage LoRA）**：<https://www.kaggle.com/code/nishantdahal/two-stage-lora-on-the-public-pool>
- **LoRA24 训练配方参考（上游源自 `lightningv08/ntl-lora24-fivefold-training`）**：<https://www.kaggle.com/code/lucasboesen/name-that-llm-train-lora24-s7>
- **开源模型底座**：<https://huggingface.co/Qwen/Qwen3.5-4B-Base> · <https://huggingface.co/Qwen/Qwen3.5-9B-Base>
- **Kaggle 竞赛主页**：<https://www.kaggle.com/competitions/name-that-llm>
