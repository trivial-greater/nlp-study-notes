# NLP Study Notes：自然语言处理学习笔记与 PyTorch 实战清单

持续记录 NLP 基础与深度学习实战笔记、关键代码逐行拆解与常见避坑点。

---

## 目录导航

### 专题笔记（`docs/`）

1. **[01. 预训练 Word2Vec 词向量、OOV 处理与 PyTorch `nn.Embedding` 接入](./docs/01-word2vec-oov-and-embedding.md)**
   - 预训练 Word2Vec 加载与 `nn.Embedding.from_pretrained` 完整 4 步流程
   - OOV（Out Of Vocabulary）与 `'<unk>'` 占位符设计
   - `index2word` / `word2index` 双向词表构建逐行拆解
   - ⚠️ 避坑重点：插入 `'<unk>'` 后如何防止 `embedding_matrix` 全体索引错位 1 位

### 配套代码（`code/`）

| 文件 | 说明 |
| :--- | :--- |
| [`word2vec_oov_embedding_demo.py`](./code/word2vec_oov_embedding_demo.py) | 完整可运行的 Word2Vec $\to$ OOV 词表扩充 $\to$ PyTorch `nn.Embedding` 修正版参考代码 |
