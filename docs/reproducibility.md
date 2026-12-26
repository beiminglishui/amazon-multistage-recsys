# 复现与交付检查

## 环境

Python 3.11–3.13，依赖范围见 pyproject.toml。已验证的 Windows CPU 环境为 Python 3.13、PyTorch 2.11、NumPy 2.2、SciPy 1.17、PyArrow 24、LightGBM 4.6、FAISS CPU 1.14、scikit-learn 1.8。附加文本测试使用 sentence-transformers 3.4.1、transformers 4.48.3，从空配置生成随机双向编码器并写入 pytest 临时目录，不访问模型服务。GitHub Actions 在 Linux Python 3.12 上执行。CUDA 环境先按驱动安装对应 PyTorch。文本索引使用 CPU FAISS。

```bash
python -m venv .venv
# PowerShell
.\.venv\Scripts\Activate.ps1
# Linux 改用 source .venv/bin/activate
python -m pip install -e ".[dev,text]" "sentence-transformers==3.4.1" "transformers==4.48.3"
python -m pytest -q
amazon-rec demo --out runs/demo
amazon-rec report --out runs/demo
```

不使用真实文本模型时可以仅安装 `.[dev]`，随机 Transformer 集成测试将跳过。运行演示本身不需要联网。Linux 与 Windows 均从仓库根目录运行。用 `python -m amazon_recsys.cli` 可代替命令行入口。

## 版本和恢复

manifest.json 记录输入文件字节摘要、代码摘要、Git 提交、配置、模型摘要、Python 和依赖。配置按 demo 默认值、--config、可重复的 --experiment、--cpu 依次覆盖。每个实验使用独立输出目录，修改数据、权重文件、配置、代码或环境后换目录。只在可信本地目录加载缓存。生成的 gzip 文件头包含时间戳，内容相同的重生成文件也可能有不同字节摘要。

相同参数重复执行会加载 Parquet、完整的窗口分组、已写入的模型、索引和验证选择。恢复粒度为已完整落盘的阶段，未完成的训练轮次或测试流需要重跑。遇到突然断电或文件损坏应指定全新输出目录。benchmark 可单独重测，report 只从产物重建表图。多线程 HNSW、CUDA、BLAS 版本与浮点舍入都可能影响并列边界。建议先单线程复核，固定代码、依赖、输入和设备。

## 合成验证记录

默认数据固定生成 112 位用户的 1,344 条评论，三分区并集 387 件。用户目标随机，少数边界请求专门覆盖时间并发、重复与缺失。未模拟 Amazon 分布。大于 500 次的频次边界通过独立样例覆盖。

在 Windows CPU 上跑出的默认演示有 112 个测试请求，融合命中 80，粗排保留 35，精排前 50 保留 22，前 20 命中 10。直接精排命中但被粗排删除的目标为 3。低频融合命中中有 4 个只来自哈希文本。验证约束选取 λ=0，最终前 20 与原序相同。可用 report.md、evaluation.json、requests.jsonl.gz 逐项复核。模型、延迟、覆盖与差值都只用于检查流水线。

| 模型种子 | 合成 Recall@300 | 合成重排前 NDCG@20 |
|---|---:|---:|
| 17 | 0.714286 | 0.027147 |
| 29 | 0.723214 | 0.012640 |
| 41 | 0.723214 | 0.009277 |

以上为固定小样本演示。候选预算接近整个合成目录，不支持对实际品类效果作推断。
