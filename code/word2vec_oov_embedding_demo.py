"""
Word2Vec 预训练词向量 + OOV (<unk>) 处理 + PyTorch nn.Embedding 接入示例

- 真实项目：取消注释 KeyedVectors.load_word2vec_format 一行加载 ./data/word2vec.txt
- 本地无词向量文件时：可直接运行本脚本，使用内置 MockKeyedVectors 验证完整对齐逻辑
"""

from __future__ import annotations


class MockKeyedVectors:
    """模拟 gensim KeyedVectors 的核心接口（便于无外部文件时直接验证对齐逻辑）"""

    def __init__(self) -> None:
        self._vectors = {
            "猫": [1.0, 0.0, 0.5, -0.2],
            "狗": [0.9, 0.1, 0.4, -0.1],
            "苹果": [-0.5, 0.8, 0.2, 0.7],
        }
        self.index_to_key = list(self._vectors.keys())
        self.vector_size = 4

    def __contains__(self, word: str) -> bool:
        return word in self._vectors

    def __getitem__(self, word: str) -> list[float]:
        return self._vectors[word]


def build_vocab_and_embedding(wv):
    import torch
    import torch.nn as nn

    # 1. 处理 OOV：在 0 号位插入 <unk>，构建双向映射
    unk_token = "<unk>"
    index2word = [unk_token] + list(wv.index_to_key)
    word2index = {word: idx for idx, word in enumerate(index2word)}

    # 2. 准备词向量矩阵（注意使用扩充后的 index2word，避免整体错位 1 位）
    num_embeddings = len(index2word)
    embedding_dim = wv.vector_size
    torch.manual_seed(42)
    embedding_matrix = torch.randn(num_embeddings, embedding_dim)

    for idx, word in enumerate(index2word):
        if word in wv:
            embedding_matrix[idx] = torch.tensor(wv[word], dtype=torch.float32)

    # 3. 创建 PyTorch Embedding 层
    embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=False)
    return index2word, word2index, embedding


if __name__ == "__main__":
    import torch

    # 真实项目用法：
    # from gensim.models import KeyedVectors
    # wv = KeyedVectors.load_word2vec_format("./data/word2vec.txt")
    wv = MockKeyedVectors()

    index2word, word2index, embedding = build_vocab_and_embedding(wv)
    print("index2word:", index2word)
    print("word2index:", word2index)

    # 测试句子：包含词表内词与 OOV 词("哈基米")
    sentence = ["猫", "喜欢", "苹果"]
    unk_id = word2index["<unk>"]
    token_ids = [word2index.get(token, unk_id) for token in sentence]
    print("sentence  :", sentence)
    print("token_ids :", token_ids)

    vec = embedding(torch.tensor(token_ids, dtype=torch.long))
    print("embedding output shape:", tuple(vec.shape))
    print("embedding vectors:\n", vec)
