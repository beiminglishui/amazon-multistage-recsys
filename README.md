# 电商商品推荐系统｜长尾召回、分层排序与次模重排

[![CPU tests](https://github.com/beiminglishui/amazon-multistage-recsys/actions/workflows/ci.yml/badge.svg)](https://github.com/beiminglishui/amazon-multistage-recsys/actions/workflows/ci.yml)

根据用户的历史评论，预测下一条评论对应的商品。项目在 Amazon Reviews 2023 上逐请求跟踪目标商品能否被召回、在哪一层被筛掉，以及重排如何改变最终列表。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/recommendation-dark.png">
  <img src="docs/figures/recommendation.png" alt="六路召回通过加权 RRF 合并。主链路由 LightGBM 从 300 件中选 100 件，用 DIN 兴趣分和排序特征训练的 LambdaRank 排至前 50，再按类目和品牌覆盖贪心重排选 20 件。" width="900">
</picture>

- **召回补到了什么**　区分低频商品的独有命中、移除通道的净变化，以及全目录内容可见性带来的差异。
- **减少精排计算损失了什么**　从同一批 300 件商品出发，比较直接精排、粗排至 100 或 50 件。单独统计原本能进前 20 却被粗排删除的目标。
- **列表能否更丰富**　在验证集限定 NDCG 相对损失，从同一批精排前 50 中选 20 件，奖励新增类目和品牌。

**实验状态**　CPU 合成数据已完成真实训练、全链路测试和性能采样。提供官方数据入口、时间回放和消融配置。Amazon 全量效果、真实语义模型收益、全量资源与 GPU 性能均待验证。仓库不包含数据与权重。

## 离线复现

从仓库根目录运行，建议 Python 3.12。安装依赖需要可用的软件包源，演示和测试不下载数据或权重。

```bash
python -m pip install -e ".[dev,text]" "sentence-transformers==3.4.1" "transformers==4.48.3"
python -m pytest -q
amazon-rec demo --out runs/demo
```

查看 `runs/demo/report.md`、`evaluation.json` 和 `latency.json`。报告提供 CSV、PNG 和 SVG，支持从已有记录重新生成。小型目录仍实际执行 300 → 100 → 50 → 20 的预算，哈希向量只验证工程流程。完整环境和三种子结果见[复现记录](docs/reproducibility.md)。

## 六路召回与长尾归因

各路分别去重、过滤和截断。融合后为每件候选保留通道来源、路内排名和原始分数，供后续排序与删路分析使用。

ItemCF 降低高活跃用户的影响，Swing 惩罚行为重叠过多的用户对，RP3β 在二部图上抑制热门偏置。SASRec 用因果注意力刻画顺序，内容近邻为缺少共现的商品提供入口，类目热门负责按偏好补充候选。独立的全局热门榜只看训练频次。

加权 RRF 累加每个命中通道的 `w / (k + rank)`，在验证集选择权重与最强单路。按商品训练交互次数分为 0、1–9、10–500 和超过 500 次四档，前两档合为低频商品。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/text-recall-dark.png">
  <img src="docs/figures/text-recall.png" alt="六路各自产生有序候选，再按路内排名做加权 RRF。图中低频目标 y 只由文本近邻找到，只有它进入融合前 300 时才算文本独有命中。另以相同请求删去文本通道后重新融合，统计命中净变化。" width="900">
</picture>

**文本独有份额**的分母是低频目标进入融合前 300 的请求数，分子是其中仅文本通道找到目标的请求数。**删路对照**固定其他通道权重，移除文本后重新融合。其他候选有机会补位，因此还要统计新增和丢失的命中。

## 排序训练与时间隔离

粗排和 DIN 每次只在更早的窗口训练。下图展示训练分区内的[时间前向堆叠](docs/temporal_oof.md)，蓝色为交给 LambdaRank 的折外样本。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/forward-scoring-dark.png">
  <img src="docs/figures/forward-scoring.png" alt="W0 预热。W1 生成训练请求，W2 由 W1 的请求训练粗排和 DIN 后打分，W3 使用 W1 至 W2 训练后打分。按请求合并折外样本训练 LambdaRank。" width="900">
</picture>

W0 只预热行为，W1 开始收集自然召回的候选和标签。给 W2 打分时，粗排和 DIN 只用 W1 的训练请求。到 W3 时，训练范围扩展到 W1 和 W2。

粗排只用召回、热度、偏好和属性特征。DIN 对每件候选激活历史行为，复用历史编码。LambdaRank 以单次请求为组，读取粗排与 DIN 的折外分数。固定候选后单独比较有无 DIN。重排将精排分经 sigmoid 映射后与首次覆盖奖励相加，比较标准贪心、Lazy Greedy、MMR 和原序。

## 官方数据与实验

使用 [Beauty_and_Personal_Care 的 5-core Leave-Last-Out 分区](https://amazon-reviews-2023.github.io/data_processing/5core.html)。取 last_out_w_his 三分区和[同品类元数据](https://amazon-reviews-2023.github.io/)，在本地准备下列路径。模型目录应是可本地加载的完整 [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) 快照。

```text
data/beauty/
  Beauty_and_Personal_Care.train.csv.gz
  Beauty_and_Personal_Care.valid.csv.gz
  Beauty_and_Personal_Care.test.csv.gz
  meta_Beauty_and_Personal_Care.jsonl.gz
models/all-MiniLM-L6-v2/
```

```bash
amazon-rec audit --config configs/official.json --data data/beauty --out runs/audit
amazon-rec train --config configs/official.json --data data/beauty --out runs/main
amazon-rec evaluate --config configs/official.json --data data/beauty --out runs/main
amazon-rec benchmark --config configs/official.json --data data/beauty --out runs/main
amazon-rec report --out runs/main
amazon-rec evaluate --config configs/official.json --data data/beauty --experiment train_content --out runs/B
amazon-rec evaluate --config configs/official.json --data data/beauty --experiment rolling --out runs/rolling
```

evaluate 自动运行同候选消融和性能采样。单独 benchmark 可复测。正式配置默认 CUDA，改用 CPU 时为同一实验的每条训练和评估命令加 `--cpu`。其他协议见[实验矩阵](docs/experiment_design.md)。

官方分区内全局模型仅用 train，测试历史可含该用户更早的验证行为。全库评估默认不过滤历史，漏召目标仍在分母内。1+999 采样热榜独立输出。LLO 允许跨用户时间交叉，另提供全局时间切分。缺少历史上架快照时，全目录开放是显式假设。评论记录无法证明购买或曝光，离线覆盖也不能直接推断线上满意度。

## 工程边界与文档

采用 CSR 分块、商品向量内存映射、窗口缓存、分块推理与逐请求压缩记录。正式配置限制每窗排序训练前缀，Swing 对高频倒排采样。建议预留 32–64 GiB 内存、12–24 GiB 显存、100 GiB 以上可用 SSD，属于容量估算。性能瓶颈预计在全库序列打分、图索引、重复对照和日志写入。

[架构与文件映射](docs/architecture.md) · [数据协议](docs/data_protocol.md) · [召回](docs/retrieval.md) · [长尾归因](docs/long_tail_analysis.md) · [时间 OOF](docs/temporal_oof.md) · [排序](docs/ranking.md) · [次模重排](docs/submodular_reranking.md) · [评估](docs/evaluation.md) · [性能](docs/performance.md)

## 数据与方法出处

- Hou 等，[Bridging Language and Items for Retrieval and Recommendation](https://arxiv.org/abs/2403.03952)。
- Sarwar 等，[Item-Based Collaborative Filtering Recommendation Algorithms](https://doi.org/10.1145/371920.372071)。Yang 等，[Large Scale Product Graph Construction for Recommendation in E-commerce](https://arxiv.org/abs/2010.05525)。
- Paudel 等，[Updatable, Accurate, Diverse, and Scalable Recommendations for Interactive Applications](https://doi.org/10.1145/2955101)，ACM TiiS，2016。[RP3β 公开实现](https://github.com/MaurizioFD/RecSys_Course_AT_PoliMi/blob/master/Recommenders/GraphBased/RP3betaRecommender.py)。
- Kang 与 McAuley，[SASRec](https://arxiv.org/abs/1808.09781)。Reimers 与 Gurevych，[Sentence-BERT](https://arxiv.org/abs/1908.10084)。Johnson 等，[FAISS](https://arxiv.org/abs/1702.08734)。
- Cormack 等，[Reciprocal Rank Fusion](https://doi.org/10.1145/1571941.1572114)。Zhou 等，[Deep Interest Network](https://arxiv.org/abs/1706.06978)。Burges 等，[LambdaRank](https://www.microsoft.com/en-us/research/publication/learning-to-rank-with-nonsmooth-cost-functions/)。
- Nemhauser、Wolsey 与 Fisher，[An analysis of approximations for maximizing submodular set functions—I](https://doi.org/10.1007/BF01588971)。
