# 请求、快照与产物

系统处理一个问题，给定请求时刻之前的评论历史，预测下一条留出的商品。离线对照共用商品键、请求和目标。一个请求只允许沿候选集合向下筛选。

| 层 | 实现（相对于 src/amazon_recsys） | 审查入口 |
|---|---|---|
| 目录与审计 | data.py · Data、Request | reviews.parquet、catalog.parquet、users.parquet、audit.json |
| 对照与频次 | metrics.py · popular_audit、sliced | popularity.json、sampled_only.json |
| 行为近邻 | graph.py · similarities、swing、aggregate | 各窗口的稀疏 npz |
| 序列 | sasrec.py · SASRec、fit_sas | sas.pt、sas.json |
| 内容 | text_ann.py · vectors、TextIndex | vectors.npy、text.faiss |
| 类目与融合 | retrieval.py · Categories、Retriever、fuse | build.json、selection.json |
| 时间特征 | training.py · windows、verify、train | W*/requests.json、raw.npz、fine.npz |
| 排序 | ranking.py · features、DIN、fit_tree | final/ 中的模型与重要性 |
| 截断与重排 | pipeline.py · stages、rerank.py · greedy | requests.jsonl.gz |
| 评估与诊断 | evaluation.py · Evaluation、metrics.py | evaluation.json、drift.json |
| 压测与出图 | benchmark.py、report.py | latency.json、benchmark.json、report.md |

## 读取一条请求

`rid` 是分区合并后按用户、毫秒时间、分区稳定排序的行号，必须和同一数据版本使用。`history` 对应模型可见的整数商品键，`routes` 每路为按名次排列的 [商品, 原始分] 数组，`pool` 为融合结果。`rough` 分数对齐 pool，`din` 和 `lambda_scores` 对齐 fine_ids。`stages` 给出筛选结果，`gains` 按选入顺序记录边际，`ranks` 中 0 表示未命中。通过 catalog.parquet 还原 parent_asin。磁盘中的用户和请求映射都只应在本地处理。

## 实现上的取舍

单机以快照为单位重建，稀疏索引与模型在窗口内共享。训练请求可按窗口限量，测试请求完整遍历。模型训练、离线对照和串行压测分别计时。来源、标签和召回分值分开传递，候选生成函数只读取个人历史与既有索引。代码没有在线 API、曝光日志或业务转化标签。
