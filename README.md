# 📧 Chinese Spam Classification System (Naive Bayes)

> 一个基于 **NLP (自然语言处理)** 技术与 **Multinomial Naive Bayes (多项式朴素贝叶斯)** 算法的高性能中文垃圾邮件检测系统。
>
> 🚀 **Author**: [korozet1](https://github.com/korozet1) | **CS Graduate Student & AI Researcher**

## 💡 项目背景与架构

本项目旨在解决海量中文邮件流中的垃圾信息过滤问题。系统构建了一个完整的机器学习闭环，涵盖从非结构化文本处理到模型部署的全流程。

| 核心模块 | 技术选型 | 技术亮点/说明 |
| :--- | :--- | :--- |
| **核心算法** | `MultinomialNB` | 基于概率论的生成式模型，特别适用于高维稀疏的文本分类任务 |
| **分词引擎** | `Jieba (Posseg)` | 启用词性标注 (POS Tagging) 的精确模式分词，支持语义过滤 |
| **文本规范化** | `Zhconv` & `Regex` | 简繁体语义对齐 + 正则表达式噪声清洗 |
| **特征工程** | `CountVectorizer` | 构建基于词频 (Term Frequency) 的向量空间模型 (VSM) |
| **模型持久化** | `Joblib` & `Pickle` | 实现模型参数与特征词表的序列化存储，支持热加载推理 |
| **数据集** | `TREC06C` | 经典的中文垃圾邮件基准数据集 |

---

## 📂 工程目录结构

项目采用**模块化分层设计**，解耦了数据处理、特征提取与模型训练环节。

```text
├── data/                     # 数据仓库 (自动构建)
│   ├── 01-原始邮件数据-xxx.csv    # 结构化后的原始语料
│   ├── 02-清洗后的数据-xxx.csv    # 经过预处理的纯净语料
│   ├── 03-模型训练数据/特征.pkl   # 序列化后的特征向量与词汇表
│   └── 04-邮件分类模型.pkl        # 训练好的贝叶斯推理模型
├── trec06c/                  # 原始数据集 (非结构化源文件)
├── 1.1邮件数据转换.py          # [ETL] 原始文件解析与分层采样划分
├── 1.2邮件数据清洗.py          # [Preprocess] 深度文本清洗与词性筛选
├── 1.3邮件特征提取.py          # [Feature] 向量空间构建与维度控制
├── 2.1模型训练.py             # [Train] 多项式贝叶斯拟合
├── 2.2模型评估.py             # [Eval] 多维性能指标评估
├── 2.3模型预测.py             # [Inference] 单样本实时推理接口
├── unzip.py                  # 工具: 数据集解压脚本
└── trec06c.zip               # 数据集压缩包
```

---

## 📥 数据集下载 (必读)

本项目依赖 **TREC06C** (中文垃圾邮件语料库) 数据集。

1.  **下载地址**:
    * **官方源**: [滑铁卢大学 - TREC06C](https://plg.uwaterloo.ca/cgi-bin/cgiwrap/gvcormac/foo06)
    * **备用源**: 可在 **Kaggle** 或 **阿里云天池** 搜索 "trec06c" 下载。
2.  **配置**: 下载后重命名为 `trec06c.zip` 并放置在项目**根目录**。

---

## 🛠️ 核心功能详解 (Technical Highlights)

### 1. 深度文本清洗与降噪 (Deep Text Normalization)
不同于简单的去停用词，本项目实施了严格的文本预处理流水线：
* **字符集统一**: 利用正则表达式 (`\u4e00-\u9fa5`) 剔除所有非中文字符，消除特殊符号、Emoji 及 HTML 标签噪声。
* **语义对齐**: 集成 `zhconv` 库，将繁体中文强制转换为简体中文，解决简繁混杂导致的特征稀疏问题。
* **基于词性的语义筛选**: 使用 `jieba.posseg` 进行词性标注，仅保留 **名词(n)**、**动词(v)**、**形容词(a)** 等具有高区分度的实词，剔除助词、介词等对分类无贡献的“功能词”。

### 2. 高维稀疏特征工程 (Sparse Feature Engineering)
* **向量空间模型**: 使用 `CountVectorizer` 将非结构化文本转换为数值型的词频矩阵。
* **维度控制**: 限制最大特征数 (`max_features=10000`)，在保留关键语义信息的同时，有效防止模型过拟合 (Overfitting) 并降低内存消耗。

### 3. 稳健的模型训练与评估 (Robust Training & Eval)
* **分层采样 (Stratified Sampling)**: 在划分训练集/测试集时，严格保持原始数据中“垃圾邮件/正常邮件”的比例，避免因数据分布不均导致的模型偏差。
* **多维指标监控**: 不仅关注**准确率 (Accuracy)**，更重点监控 **精确率 (Precision)** 和 **召回率 (Recall)**，确保模型在拦截垃圾邮件的同时，尽可能减少对正常邮件的误判。

### 4. 工业级模型持久化 (Serialization & Persistence)
* **推理与训练解耦**: 将训练好的模型对象 (`.pkl`) 与特征词表分离存储。
* **实时推理支持**: 预测脚本可直接加载序列化文件，无需重新训练即可对新邮件进行毫秒级分类预测。

---

## 🚀 快速启动 (Quick Start)

### 1. 环境构建
```bash
pip install pandas scikit-learn jieba zhconv tqdm joblib
```

### 2. 数据流水线执行 (Data Pipeline)
按顺序执行以下脚本，完成从原始数据到特征矩阵的转换：

```bash
# 1. 解压数据
python unzip.py

# 2. ETL与数据集划分
python 1.1邮件数据转换.py

# 3. 执行文本清洗与规范化
python 1.2邮件数据清洗.py

# 4. 构建特征工程与词表
python 1.3邮件特征提取.py
```

### 3. 模型训练与部署 (Training & Deployment)

```bash
# 1. 训练贝叶斯分类器
python 2.1模型训练.py

# 2. 评估模型性能 (输出 Precision/Recall/F1)
python 2.2模型评估.py

# 3. 启动推理演示 (Demo)
python 2.3模型预测.py
```

---

## 📊 性能表现

在 TREC06C 测试集上，模型展现了优异的分类能力（示例指标）：
* **Accuracy**: > 95%
* **Precision (Spam)**: 高精度拦截，误杀率极低。
* **Inference Speed**: < 10ms / sample

---

## 🤝 Contributing
欢迎提交 PR 优化特征提取逻辑（如尝试 TF-IDF）或接入深度学习模型（LSTM/BERT）。

**Happy Coding!** 🎉
