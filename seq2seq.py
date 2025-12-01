import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
import seaborn as sns

# 设置随机种子
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# ==============================
# 1. 数据准备
# ==============================

class Vocabulary:
    """词汇表类"""

    def __init__(self):
        self.word2idx = {'<PAD>': 0, '<SOS>': 1, '<EOS>': 2, '<UNK>': 3}
        self.idx2word = {0: '<PAD>', 1: '<SOS>', 2: '<EOS>', 3: '<UNK>'}
        self.idx = 4

    def add_sentence(self, sentence):
        """添加句子中的所有单词"""
        for word in sentence.split():
            self.add_word(word)

    def add_word(self, word):
        """添加单个单词"""
        if word not in self.word2idx:
            self.word2idx[word] = self.idx
            self.idx2word[self.idx] = word
            self.idx += 1

    def __len__(self):
        return len(self.word2idx)


def create_sample_data():
    """创建简单的日期格式转换样本数据"""
    # 输入: "25 Feb 2024" -> 输出: "2024-02-25"
    samples = [
        ("25 Feb 2024", "2024-02-25"),
        ("15 Jan 2023", "2023-01-15"),
        ("3 Mar 2022", "2022-03-03"),
        ("10 Dec 2021", "2021-12-10"),
        ("31 Oct 2020", "2020-10-31"),
        ("7 Jul 2019", "2019-07-07"),
        ("20 May 2018", "2018-05-20"),
        ("1 Apr 2017", "2017-04-01"),
        ("30 Nov 2016", "2016-11-30"),
        ("12 Sep 2015", "2015-09-12")
    ]

    # 构建词汇表
    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()

    # 添加特殊token
    for src, tgt in samples:
        src_vocab.add_sentence(src)
        tgt_vocab.add_sentence(tgt)

    return samples, src_vocab, tgt_vocab


class DateDataset(Dataset):
    """自定义数据集"""

    def __init__(self, samples, src_vocab, tgt_vocab):
        self.samples = samples
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        src_text, tgt_text = self.samples[idx]

        # 将文本转换为索引
        src_indices = [self.src_vocab.word2idx.get(word, self.src_vocab.word2idx['<UNK>'])
                       for word in src_text.split()]
        tgt_indices = [self.tgt_vocab.word2idx.get(word, self.tgt_vocab.word2idx['<UNK>'])
                       for word in tgt_text.split()]

        # 添加开始和结束token
        src_indices = [self.src_vocab.word2idx['<SOS>']] + src_indices + [self.src_vocab.word2idx['<EOS>']]
        tgt_indices = [self.tgt_vocab.word2idx['<SOS>']] + tgt_indices + [self.tgt_vocab.word2idx['<EOS>']]

        return {
            'src': torch.tensor(src_indices, dtype=torch.long),
            'tgt': torch.tensor(tgt_indices, dtype=torch.long),
            'src_text': src_text,
            'tgt_text': tgt_text
        }

# ==============================
# 2. 编码器实现
# ==============================

class Encoder(nn.Module):
    """编码器 - 将输入序列编码为上下文向量"""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers=1, dropout=0.1):
        super(Encoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        # GRU/LSTM层
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,  # 使用双向GRU
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        # 双向GRU的输出需要合并
        self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc_cell = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: (batch_size, seq_len)
        embedding = self.dropout(self.embedding(x))
        # embedding shape: (batch_size, seq_len, embedding_dim)

        outputs, hidden = self.gru(embedding)
        # outputs shape: (batch_size, seq_len, hidden_dim * 2) [双向]
        # hidden shape: (num_layers * 2, batch_size, hidden_dim)

        # 将双向的hidden state合并
        hidden = hidden.view(self.num_layers, 2, -1, self.hidden_dim)
        hidden_forward = hidden[:, 0, :, :]  # 前向
        hidden_backward = hidden[:, 1, :, :]  # 后向

        # 合并双向隐藏状态
        hidden_combined = torch.cat((hidden_forward, hidden_backward), dim=2)
        hidden_combined = self.fc_hidden(hidden_combined)

        return outputs, hidden_combined


# ==============================
# 3. 注意力机制实现
# ==============================

class Attention(nn.Module):
    """Bahdanau注意力机制"""

    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attn = nn.Linear(hidden_dim * 3, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        # hidden shape: (batch_size, hidden_dim)
        # encoder_outputs shape: (batch_size, seq_len, hidden_dim * 2)

        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]

        # 重复hidden state以匹配encoder outputs的序列长度
        hidden_repeated = hidden.unsqueeze(1).repeat(1, src_len, 1)
        # hidden_repeated shape: (batch_size, src_len, hidden_dim)

        # 计算注意力分数
        energy = torch.tanh(self.attn(torch.cat((hidden_repeated, encoder_outputs), dim=2)))
        # energy shape: (batch_size, src_len, hidden_dim)

        attention = self.v(energy).squeeze(2)
        # attention shape: (batch_size, src_len)

        # 应用softmax获取注意力权重
        attention_weights = torch.softmax(attention, dim=1)
        # attention_weights shape: (batch_size, src_len)

        return attention_weights


# ==============================
# 4. 解码器实现（带注意力）
# ==============================

class Decoder(nn.Module):
    """带注意力机制的解码器"""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers=1, dropout=0.1):
        super(Decoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.attention = Attention(hidden_dim)

        # GRU的输入包括：嵌入向量 + 上下文向量
        self.gru = nn.GRU(
            input_size=embedding_dim + hidden_dim * 2,  # 双向编码器输出维度是hidden_dim*2
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )

        # 输出层
        self.fc_out = nn.Linear(hidden_dim * 3 + embedding_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden, encoder_outputs):
        # x shape: (batch_size, 1) - 当前输入token
        # hidden shape: (batch_size, hidden_dim) - 当前隐藏状态
        # encoder_outputs shape: (batch_size, seq_len, hidden_dim * 2)

        # 嵌入当前输入
        embedded = self.dropout(self.embedding(x))
        # embedded shape: (batch_size, 1, embedding_dim)

        # 计算注意力权重
        attention_weights = self.attention(hidden, encoder_outputs)
        # attention_weights shape: (batch_size, src_len)

        # 计算上下文向量
        attention_weights = attention_weights.unsqueeze(1)
        # attention_weights shape: (batch_size, 1, src_len)

        context_vector = torch.bmm(attention_weights, encoder_outputs)
        # context_vector shape: (batch_size, 1, hidden_dim * 2)

        # 将嵌入向量和上下文向量拼接作为GRU输入
        gru_input = torch.cat((embedded, context_vector), dim=2)
        # gru_input shape: (batch_size, 1, embedding_dim + hidden_dim * 2)

        # GRU前向传播
        output, hidden = self.gru(gru_input, hidden.unsqueeze(0))
        # output shape: (batch_size, 1, hidden_dim)
        # hidden shape: (1, batch_size, hidden_dim)

        # 准备最终输出
        embedded = embedded.squeeze(1)
        output = output.squeeze(1)
        context_vector = context_vector.squeeze(1)

        prediction = self.fc_out(torch.cat((output, context_vector, embedded), dim=1))
        # prediction shape: (batch_size, vocab_size)

        return prediction, hidden.squeeze(0), attention_weights.squeeze(1)


# ==============================
# 5. Seq2Seq模型整合
# ==============================

class Seq2Seq(nn.Module):
    """完整的Seq2Seq模型"""

    def __init__(self, encoder, decoder, device):
        super(Seq2Seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        # src shape: (batch_size, src_len)
        # tgt shape: (batch_size, tgt_len)

        batch_size = src.shape[0]
        tgt_len = tgt.shape[1]
        tgt_vocab_size = self.decoder.vocab_size

        # 存储输出
        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size).to(self.device)

        # 编码器前向传播
        encoder_outputs, hidden = self.encoder(src)

        # 解码器的第一个输入是<SOS> token
        decoder_input = tgt[:, 0].unsqueeze(1)  # (batch_size, 1)

        # 逐步解码
        for t in range(1, tgt_len):
            # 解码器前向传播
            output, hidden, _ = self.decoder(decoder_input, hidden, encoder_outputs)

            # 存储输出
            outputs[:, t, :] = output

            # 决定下一个输入：使用真实标签或模型预测
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)
            decoder_input = tgt[:, t].unsqueeze(1) if teacher_force else top1.unsqueeze(1)

        return outputs


# ==============================
# 6. 训练和评估函数
# ==============================

def collate_fn(batch):
    """自定义批次处理函数"""
    src_batch = [item['src'] for item in batch]
    tgt_batch = [item['tgt'] for item in batch]
    src_texts = [item['src_text'] for item in batch]
    tgt_texts = [item['tgt_text'] for item in batch]

    # 填充到相同长度
    src_batch = nn.utils.rnn.pad_sequence(src_batch, padding_value=0, batch_first=True)
    tgt_batch = nn.utils.rnn.pad_sequence(tgt_batch, padding_value=0, batch_first=True)

    return {
        'src': src_batch,
        'tgt': tgt_batch,
        'src_texts': src_texts,
        'tgt_texts': tgt_texts
    }


def train_epoch(model, dataloader, optimizer, criterion, clip):
    """训练一个epoch"""
    model.train()
    epoch_loss = 0

    for batch in tqdm(dataloader, desc="Training"):
        src = batch['src'].to(device)
        tgt = batch['tgt'].to(device)

        optimizer.zero_grad()

        # 前向传播
        output = model(src, tgt, teacher_forcing_ratio=0.5)

        # 计算损失（忽略<pad> token）
        output_dim = output.shape[-1]
        output = output[:, 1:].reshape(-1, output_dim)  # 跳过<SOS>
        tgt = tgt[:, 1:].reshape(-1)  # 跳过<SOS>

        loss = criterion(output, tgt)

        # 反向传播
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

        optimizer.step()
        epoch_loss += loss.item()

    return epoch_loss / len(dataloader)


def evaluate(model, dataloader, criterion):
    """评估模型"""
    model.eval()
    epoch_loss = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)

            # 前向传播（关闭teacher forcing）
            output = model(src, tgt, teacher_forcing_ratio=0)

            # 计算损失
            output_dim = output.shape[-1]
            output = output[:, 1:].reshape(-1, output_dim)
            tgt = tgt[:, 1:].reshape(-1)

            loss = criterion(output, tgt)
            epoch_loss += loss.item()

    return epoch_loss / len(dataloader)


def translate_sentence(model, sentence, src_vocab, tgt_vocab, max_len=20):
    """翻译单个句子"""
    model.eval()

    # 将句子转换为索引
    tokens = sentence.split()
    indices = [src_vocab.word2idx.get(token, src_vocab.word2idx['<UNK>']) for token in tokens]
    indices = [src_vocab.word2idx['<SOS>']] + indices + [src_vocab.word2idx['<EOS>']]
    src_tensor = torch.tensor(indices).unsqueeze(0).to(device)

    with torch.no_grad():
        # 编码
        encoder_outputs, hidden = model.encoder(src_tensor)

        # 解码器输入从<SOS>开始
        decoder_input = torch.tensor([[tgt_vocab.word2idx['<SOS>']]]).to(device)

        decoded_words = []
        attention_weights = []

        for _ in range(max_len):
            output, hidden, attention = model.decoder(decoder_input, hidden, encoder_outputs)

            # 获取预测的单词
            top1 = output.argmax(1)

            # 保存注意力权重
            attention_weights.append(attention.cpu().numpy())

            # 如果是<EOS>则停止
            if top1.item() == tgt_vocab.word2idx['<EOS>']:
                break

            # 保存预测的单词
            decoded_words.append(tgt_vocab.idx2word[top1.item()])

            # 下一个输入是当前的预测
            decoder_input = top1.unsqueeze(1)

        # 合并注意力权重
        attention_weights = np.concatenate(attention_weights, axis=0)

    return ' '.join(decoded_words), attention_weights

def plot_attention(attention, source, target):
    """绘制注意力权重热图"""
    fig, ax = plt.subplots(figsize=(8, 6))

    # 创建热图
    cax = ax.matshow(attention, cmap='viridis')

    # 设置标签
    ax.set_xticks(range(len(source.split())))
    ax.set_yticks(range(len(target.split())))

    ax.set_xticklabels(source.split(), rotation=45)
    ax.set_yticklabels(target.split())

    plt.colorbar(cax)
    plt.title("Attention Weights")
    plt.tight_layout()
    plt.show()
def plot_training_history(train_losses, val_losses):
    """绘制训练历史"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', linewidth=2)
    plt.plot(val_losses, label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training History', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def main():
    # 超参数
    EMBEDDING_DIM = 128
    HIDDEN_DIM = 256
    NUM_LAYERS = 2
    DROPOUT = 0.2
    BATCH_SIZE = 4
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 50
    CLIP = 1.0

    print("=" * 60)
    print("开始Seq2Seq模型训练")
    print("=" * 60)

    # 1. 准备数据
    print("\n1. 准备数据...")
    samples, src_vocab, tgt_vocab = create_sample_data()

    # 分割训练和验证集
    train_size = int(0.8 * len(samples))
    train_samples = samples[:train_size]
    val_samples = samples[train_size:]

    train_dataset = DateDataset(train_samples, src_vocab, tgt_vocab)
    val_dataset = DateDataset(val_samples, src_vocab, tgt_vocab)

    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                                  shuffle=True, collate_fn=collate_fn)
    val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                                shuffle=False, collate_fn=collate_fn)

    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    print(f"源词汇表大小: {len(src_vocab)}")
    print(f"目标词汇表大小: {len(tgt_vocab)}")

    # 2. 初始化模型
    print("\n2. 初始化模型...")
    encoder = Encoder(len(src_vocab), EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT)
    decoder = Decoder(len(tgt_vocab), EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT)

    model = Seq2Seq(encoder, decoder, device).to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 3. 定义优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # 忽略<pad> token

    # 4. 训练循环
    print("\n3. 开始训练...")
    train_losses = []
    val_losses = []

    best_val_loss = float('inf')

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        print("-" * 40)

        # 训练
        train_loss = train_epoch(model, train_dataloader, optimizer, criterion, CLIP)
        train_losses.append(train_loss)

        # 验证
        val_loss = evaluate(model, val_dataloader, criterion)
        val_losses.append(val_loss)

        print(f"训练损失: {train_loss:.4f}, 验证损失: {val_loss:.4f}")

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_seq2seq_model.pth')
            print(f"保存最佳模型 (验证损失: {val_loss:.4f})")

    # 5. 可视化训练过程
    print("\n4. 可视化训练过程...")
    plot_training_history(train_losses, val_losses)

    # 6. 测试模型
    print("\n5. 测试模型...")
    model.load_state_dict(torch.load('best_seq2seq_model.pth'))

    # 测试几个例子
    test_sentences = ["25 Feb 2024", "15 Jan 2023", "10 Dec 2021"]

    print("\n翻译结果:")
    print("-" * 40)
    for sentence in test_sentences:
        translation, attention = translate_sentence(model, sentence, src_vocab, tgt_vocab)
        print(f"输入: {sentence}")
        print(f"输出: {translation}")
        print(f"期望: {sentence.split()[2]}-{sentence.split()[1]}-{sentence.split()[0]}")

        # 可视化注意力
        if translation:
            plot_attention(attention, sentence, translation)
        print("-" * 40)
    # 7. 模型结构总结
    print("\n6. 模型结构总结:")
    print("=" * 60)
    print("编码器结构:")
    print("  - 嵌入层: 词嵌入维度 =", EMBEDDING_DIM)
    print("  - GRU层: 隐藏维度 =", HIDDEN_DIM, "层数 =", NUM_LAYERS, "(双向)")
    print("\n解码器结构:")
    print("  - 嵌入层: 词嵌入维度 =", EMBEDDING_DIM)
    print("  - 注意力: Bahdanau注意力机制")
    print("  - GRU层: 隐藏维度 =", HIDDEN_DIM, "层数 =", NUM_LAYERS)
    print("\n训练配置:")
    print("  - 批次大小:", BATCH_SIZE)
    print("  - 学习率:", LEARNING_RATE)
    print("  - 总训练轮数:", NUM_EPOCHS)
    print("=" * 60)
if __name__ == "__main__":
    main()