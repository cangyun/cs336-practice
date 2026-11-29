# CS336 练习

单张 RTX 5090 D v2 上从随机权重训练一个 **149M 中英语言模型**。本次练习以累计 **20 亿 token** 收官，包含分词器、模型、训练与评测代码，以及实际训练的中英文验证曲线。

## 最终底座

| 项目 | 配置 |
| --- | --- |
| 参数量 | 149,253,888 |
| 网络 | Dense Decoder-only Transformer，18 层，隐藏宽度 768 |
| 注意力 | 因果 GQA，12 个 Q 头、3 个 KV 头、头维 64，RoPE |
| 前馈与归一化 | SwiGLU 宽度 2,048，Pre-RMSNorm 与末尾 RMSNorm |
| 上下文与词表 | 1,024 token，自训 49,152 词 byte-level BPE，输入输出权重共享 |
| 训练目标 | 共 2,000,000,000 个下一 token 目标，中文约 75%，英文约 25% |

[模型配置](configs/dense_149m.toml) · [最终训练阶段配置](configs/dense_149m_replay_2b.toml) · [分词器](tokenizer/tokenizer.json) · [BPE 学习笔记](docs/byte-level-bpe.md)

## 训练曲线

![中文和英文验证交叉熵随累计 token 的变化](results/validation-loss.png)

| 检查点 | 中文验证 CE | 英文验证 CE |
| --- | ---: | ---: |
| 3.2768 亿首轮 | 3.3942 | 2.6612 |
| 10 亿回放 | 3.5070 | 2.7049 |
| 11.2 亿网页分支 | 3.6882 | 2.7720 |
| 11.2 亿故事对话分支 | 3.4002 | 2.8114 |
| **20 亿最终底座** | **3.2301** | **2.4851** |

各阶段使用相同的中英文保留验证流。曲线横轴是累计训练目标数，包含回放。实线为最终底座的权重路线，虚线为对照支线。最终阶段从 11.2 亿网页分支的权重开始，用包含旧语料回放和故事对话文本的混合池继续预训练。 [逐次验证 CSV](results/validation-loss.csv)

## 下载并试跑

在 [20 亿最终版 Release](https://github.com/cangyun/cs336-practice/releases/tag/final-2b) 下载 `weights-2b.pt`，保存到本仓库的 `checkpoints/`。它是本项目的预训练底座快照。

```powershell
gh release download final-2b --repo cangyun/cs336-practice --pattern weights-2b.pt --dir checkpoints
python -m pip install torch==2.8.0 numpy==1.26.4 tokenizers==0.21.0
python -X utf8 -m scripts.generate_dense --config configs/dense_149m.toml --tokenizer tokenizer/tokenizer.json --weights checkpoints/weights-2b.pt --device cpu --temperature 0 --max-new-tokens 48 --prompt "雨停了。小满推开咖啡馆的门，发现"
```

验证使用 Python 3.11。模型 SHA-256 为 `b7f4d448ba5ac56f7618ca0ec2a17f097a254279c01fce4da2a2ac0aed0bde0f`。

## 代码导航

- `dense_llm/` 包含模型、分语种 token 流和对话工具。
- `scripts/` 包含分词器拟合、语料准备、训练、推理及评测的入口。
- `configs/` 保存 149M 的首轮、续训与对照配置，也保留早期 0.782B 方案供学习参考。
- `tokenizer/` 对应本次发布的 149M 权重。
