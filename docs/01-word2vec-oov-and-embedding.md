# 01. 预训练 Word2Vec 词向量、OOV 处理与 PyTorch `nn.Embedding` 接入

本文整理将预训练 Word2Vec 词向量导入 PyTorch `nn.Embedding` 词嵌入层的标准 4 步工程流程，重点拆解 **OOV（未登录词）处理**与**词向量矩阵索引对齐避坑**。

---

## 一、核心知识清单

### 1. 什么是 OOV（Out Of Vocabulary）？
- **定义**：推理或训练文本中出现了**预训练词表里没有收录的词**（如生僻词、新词、错别字、专有名词）。
- **危害**：直接按词查表（`word2index[word]`）会抛出 `KeyError` 报错。
- **标准解法**：在词表头部预留一个特殊占位符 **`'<unk>'`**（unknown，通常占索引 `0`），查表时统一写成 `word2index.get(word, word2index['<unk>'])`，所有未登录词自动回落到编号 `0`。

### 2. 双向词表构建逐行拆解

```python
unk_token = '<unk>'
index2word = [unk_token] + wv.index_to_key
word2index = {word: index for index, word in enumerate(index2word)}
```

假设原预训练词表 `wv.index_to_key` 为 `['猫', '狗', '苹果']`：

| 代码 | 结果示例 | 核心作用 |
| :--- | :--- | :--- |
| `index2word = [unk_token] + wv.index_to_key` | `['<unk>', '猫', '狗', '苹果']` | **编号 $\to$ 词**：0 号位留给 `'<unk>'`，其余词顺延后移 1 位 |
| `word2index = {word: index for index, word in enumerate(index2word)}` | `{'<unk>': 0, '猫': 1, '狗': 2, '苹果': 3}` | **词 $\to$ 编号**：把汉字文本转成神经网络能接收的整数 ID |

---

## 二、预训练 Word2Vec 接入 PyTorch 的完整 4 步流程

```python
import torch
import torch.nn as nn
from gensim.models import KeyedVectors

# 1. 加载预训练词向量
wv = KeyedVectors.load_word2vec_format('./data/word2vec.txt')

# 2. 处理 OOV：在 0 号位插入 <unk> 并构建双向映射
unk_token = '<unk>'
index2word = [unk_token] + wv.index_to_key
word2index = {word: index for index, word in enumerate(index2word)}

# 3. 准备词向量矩阵（⚠️ 必须使用扩充后的 index2word，防止错位！）
num_embeddings = len(index2word)
embedding_dim = wv.vector_size
embedding_matrix = torch.randn(num_embeddings, embedding_dim) # 0 号 <unk> 保留随机初始化（或全 0）

for index, word in enumerate(index2word):
    if word in wv:
        embedding_matrix[index] = torch.tensor(wv[word], dtype=torch.float32)

# 4. 创建 PyTorch Embedding 层
# freeze=True 表示冻结预训练词向量不随反向传播更新；freeze=False 允许微调
embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=False)
```

---

## 三、⚠️ 高频踩坑点：第 3 步索引错位 1 位

如果在第 2 步给词表头部加上了 `'<unk>'`，但第 3 步**忘记把 `wv.index_to_key` 同步改成 `index2word`**：

```python
# ❌ 错误写法（词表加了 <unk>，矩阵却仍按旧表填）
num_embeddings = len(wv.index_to_key)          # 长度少 1！
for index, word in enumerate(wv.index_to_key): # index=0 写入了 '猫' 的向量！
    embedding_matrix[index] = torch.tensor(wv[word])
```

- **后果**：
  1. 矩阵总行数少了 1 行，查最后一个词时会直接 **IndexError 越界**。
  2. `embedding_matrix[0]` 装的是 `'猫'` 的向量，而 `word2index['猫'] == 1`，**所有词的向量全体错位 1 位**！
- **✅ 正确写法**：矩阵行数取 `len(index2word)`，遍历 `enumerate(index2word)`，仅当 `word in wv` 时填入 `wv[word]`，让 `0` 号位安稳留给 `'<unk>'`。

---

## 四、实用延伸：`nn.Embedding.from_pretrained` 关键参数

- **`freeze=True`（默认）**：冻结词向量权重（`requires_grad=False`），训练快、防小数据集过拟合。
- **`freeze=False`**：把预训练向量当作良好初始值，允许在下游任务中继续微调（Fine-tune）。
- **`padding_idx`**：若词表中还加入了 `'<pad>'`（用于变长句子补齐），可传入 `padding_idx=word2index['<pad>']`，让填充位的向量恒为全 0 且不参与梯度更新。

配套完整代码见：[`code/word2vec_oov_embedding_demo.py`](../code/word2vec_oov_embedding_demo.py)
