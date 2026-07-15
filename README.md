# Mini LM

这是一个**学习阶段**的 PyTorch 项目，用来实现和理解
Decoder-only Transformer 的核心模块。

项目的目标不是追求模型效果，也不是搭建完整训练系统，
而是把 Transformer 里的关键计算路径亲手写出来、跑起来、测起来。

## 这个项目是什么

目前这个仓库更适合被理解为：

> 一个面向学习的最小语言模型骨架  
> 用来练习 Transformer 核心组件实现，而不是一个完整可用的大模型训练项目

## 目标

- 理解每个模块在做什么
- 验证这些模块是否真的能正确前向传播

## 学习目标

这个项目主要围绕下面几个问题展开：

- token 是怎么变成向量的
- self-attention 是怎么计算的
- causal mask 为什么能阻止看到未来信息
- RoPE 是怎么把位置信息编码进 attention 的
- RMSNorm、SwiGLU 这些现代结构为什么会出现在 LLM 中
- 多层 TransformerBlock 串起来之后，logits 是怎么输出的

## 当前已经实现的内容

目前已经跑通了这些模块：

- `Embedding`
- `Linear`
- `RMSNorm`
- `Rotary Positional Embedding (RoPE)`
- `Scaled Dot-Product Attention`
- `Causal Multi-Head Self-Attention`
- `SwiGLU Feed-Forward Network`
- `TransformerBlock`
- `TransformerLM`

当前模型支持：

- 输入 `[batch_size, sequence_length]` 形状的 token ids
- 输出 `[batch_size, sequence_length, vocab_size]` 形状的 logits
- 完成最小前向传播
- 通过模块级测试和基础 smoke test

## 项目结构

```text
src/mini_lm/
├── config.py
├── embedding.py
├── linear.py
├── rmsnorm.py
├── rope.py
├── attention.py
├── ffn.py
├── block.py
└── transformer_lm.py
```

依赖关系大致如下：

```text
config.py
embedding.py
linear.py
rmsnorm.py
rope.py
      │
      ▼
attention.py ─────┐
                  │
ffn.py ───────────┤
                  ▼
               block.py
                  │
                  ▼
          transformer_lm.py
```

## 运行方式

运行一个最小前向传播示例：

```bash
python main.py
```

运行 smoke test：

```bash
python scripts/smoke_test.py
```

运行单元测试：

```bash
python -m pytest
```

## 当前还没有做的部分

这个项目**还处在学习和搭骨架阶段**。

下面这些完整语言模型工程里常见的内容，目前还没有实现：

- loss 计算
- optimizer
- learning rate schedule
- gradient clipping
- 数据集采样与 batch pipeline
- checkpoint save/load
- tokenizer
- 文本生成
- KV cache


并非：

> 一个已经具备训练、推理、部署能力的完整 LLM 项目

## 我希望通过这个项目学到什么

相比“调包调用现成模型”，我更想先把底层结构吃透。

这个仓库对我来说最重要的价值是：

- 把博客里抽象的模块变成可运行代码
- 理清张量形状在各模块之间怎么流动


## 后续计划

接下来如果继续完善，我准备按这个顺序推进：

1. 加上训练所需的 loss 与优化器
2. 接入最小数据管线
3. 支持简单文本生成
4. 继续补充测试与实验记录

## 说明

这个仓库的意义是：

- 不跳过底层
- 不只会调用 API
- 先把原理落实成代码
