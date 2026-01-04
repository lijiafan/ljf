"""
步骤4：训练草图生成模型（VAE） - 针对(100, 4)坐标数据
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import glob
import matplotlib.pyplot as plt
from tqdm import tqdm
import random
from config import config

print("="*60)
print("步骤4：训练草图生成模型（VAE）")
print("="*60)

# ========== 1. 加载坐标数据 ==========
def load_coordinate_data():
    """加载坐标数据 (100, 4) 格式"""
    print("📥 加载坐标数据...")
    
    # 从coordinate_files加载数据
    base_dir = os.path.join(config.QUICKDRAW_414K_PATH, "coordinate_files", "train")
    
    print(f"坐标数据目录: {base_dir}")
    
    if not os.path.exists(base_dir):
        print(f"❌ 错误：坐标目录不存在 {base_dir}")
        print("将使用模拟数据")
        return create_mock_data()
    
    # 使用指定的类别
    categories = config.GENERATION['selected_categories']
    print(f"使用类别: {categories}")
    
    all_sequences = []
    all_labels = []
    
    for label_idx, category in enumerate(categories):
        category_dir = os.path.join(base_dir, category)
        
        if not os.path.exists(category_dir):
            print(f"⚠️  警告: 类别 {category} 不存在")
            continue
        
        npy_files = glob.glob(os.path.join(category_dir, "*.npy"))
        
        if not npy_files:
            print(f"⚠️  警告: 类别 {category} 没有.npy文件")
            continue
        
        category_samples = []
        
        for npy_file in npy_files[:5]:  # 每个类别只加载5个文件
            try:
                data = np.load(npy_file)
                
                # 检查数据形状
                print(f"  文件 {os.path.basename(npy_file)}: 形状 {data.shape}")
                
                if len(data.shape) == 3 and data.shape[1] == 100 and data.shape[2] == 4:
                    # (n_samples, 100, 4) 直接使用
                    samples = data
                elif len(data.shape) == 2 and data.shape[0] == 100 and data.shape[1] == 4:
                    # (100, 4) 单个样本，添加批次维度
                    samples = data[np.newaxis, :, :]
                elif len(data.shape) == 2 and data.shape[1] == 400:
                    # (n_samples, 400) 展平的(100*4)，需要重塑
                    samples = data.reshape(-1, 100, 4)
                else:
                    print(f"  跳过 {os.path.basename(npy_file)}: 不支持的形状 {data.shape}")
                    continue
                
                category_samples.append(samples)
                
            except Exception as e:
                print(f"  加载失败 {os.path.basename(npy_file)}: {e}")
        
        if category_samples:
            try:
                class_data = np.concatenate(category_samples, axis=0)
                
                # 限制样本数
                max_samples = 200
                if len(class_data) > max_samples:
                    indices = np.random.choice(len(class_data), max_samples, replace=False)
                    class_data = class_data[indices]
                
                class_labels = np.full(len(class_data), label_idx)
                
                all_sequences.append(class_data)
                all_labels.append(class_labels)
                
                print(f"  ✅ {category}: {len(class_data)} 个序列，形状 {class_data.shape}")
                
                # 显示第一个序列的信息
                if len(class_data) > 0:
                    print(f"    示例序列范围: x[{class_data[0, :, 0].min():.2f}, {class_data[0, :, 0].max():.2f}], "
                          f"y[{class_data[0, :, 1].min():.2f}, {class_data[0, :, 1].max():.2f}]")
                    
            except Exception as e:
                print(f"  ❌ {category}: 数据合并失败: {e}")
        else:
            print(f"  ❌ {category}: 0 个有效序列")
    
    if not all_sequences:
        print("❌ 没有加载到真实数据，使用模拟数据")
        return create_mock_data()
    
    sequences = np.concatenate(all_sequences, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    
    print(f"\n✅ 坐标数据加载完成:")
    print(f"   总序列数: {len(sequences)}")
    print(f"   序列形状: {sequences.shape}")  # 应该是 (n_samples, 100, 4)
    print(f"   特征说明: 每行 [x, y, pen_state, pressure?]")
    
    return sequences, labels, categories

def create_mock_data():
    """创建模拟的(100, 4)坐标数据"""
    print("🎲 创建模拟(100, 4)数据...")
    
    categories = config.GENERATION['selected_categories']
    n_samples = 300
    seq_length = 100
    n_features = 4  # x, y, pen_state, pressure
    
    sequences = np.zeros((n_samples, seq_length, n_features), dtype=np.float32)
    labels = []
    
    for i, category in enumerate(categories):
        n_class_samples = n_samples // len(categories)
        start_idx = i * n_class_samples
        end_idx = start_idx + n_class_samples
        
        # 为每个类别生成不同的轨迹模式
        for j in range(start_idx, end_idx):
            # 生成基本轨迹
            if category == 'cat':
                # 猫：圆形头 + 三角形耳朵
                t = np.linspace(0, 2*np.pi, seq_length)
                sequences[j, :, 0] = np.sin(t) * 0.5  # x坐标
                sequences[j, :, 1] = np.cos(t) * 0.5  # y坐标
            elif category == 'dog':
                # 狗：椭圆形身体
                t = np.linspace(0, 2*np.pi, seq_length)
                sequences[j, :, 0] = np.sin(t) * 0.7  # x坐标
                sequences[j, :, 1] = np.cos(t) * 0.3  # y坐标
            elif category == 'house':
                # 房子：方形 + 三角形屋顶
                t = np.linspace(0, 1, seq_length)
                sequences[j, :, 0] = np.sin(4*np.pi*t) * 0.5  # x坐标
                sequences[j, :, 1] = np.abs(np.cos(2*np.pi*t)) * 0.6  # y坐标
            elif category == 'car':
                # 车：矩形
                t = np.linspace(0, 1, seq_length)
                sequences[j, :, 0] = np.sin(2*np.pi*t) * 0.6  # x坐标
                sequences[j, :, 1] = np.cos(4*np.pi*t) * 0.3  # y坐标
            elif category == 'tree':
                # 树：三角形 + 树干
                t = np.linspace(0, 1, seq_length)
                sequences[j, :, 0] = np.sin(3*np.pi*t) * 0.4  # x坐标
                sequences[j, :, 1] = np.cos(2*np.pi*t) * 0.7  # y坐标
            else:
                # 其他类别：随机轨迹
                sequences[j, :, 0] = np.cumsum(np.random.randn(seq_length) * 0.05)
                sequences[j, :, 1] = np.cumsum(np.random.randn(seq_length) * 0.05)
            
            # 添加笔的状态（模拟提笔和落笔）
            for k in range(0, seq_length, 20):
                sequences[j, k:min(k+15, seq_length), 2] = 1  # 笔落下
                sequences[j, min(k+15, seq_length):min(k+20, seq_length), 2] = 0  # 笔提起
            
            # 添加压力信息（0-1之间）
            sequences[j, :, 3] = np.random.uniform(0.3, 0.8, seq_length)
            
            # 添加类别特定的偏移
            sequences[j, :, 0] += i * 0.1
            sequences[j, :, 1] += i * 0.05
            
            labels.append(i)
    
    labels = np.array(labels)
    
    print(f"模拟数据: {len(sequences)} 个序列")
    print(f"数据形状: {sequences.shape}")
    print(f"示例序列范围: x[{sequences[0, :, 0].min():.2f}, {sequences[0, :, 0].max():.2f}], "
          f"y[{sequences[0, :, 1].min():.2f}, {sequences[0, :, 1].max():.2f}]")
    
    return sequences, labels, categories

# ========== 2. VAE模型定义 ==========
class CoordinateVAE(nn.Module):
    """针对(100, 4)坐标数据的VAE模型"""
    def __init__(self, seq_length=100, n_features=4, latent_dim=32, num_classes=5):
        super().__init__()
        
        self.seq_length = seq_length
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        input_dim = seq_length * n_features
        
        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        # 潜在空间参数
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)
        
        # 类别嵌入
        self.class_embedding = nn.Embedding(num_classes, latent_dim)
        
        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim * 2, 128),  # z + 类别嵌入
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(256, input_dim),
        )
    
    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z, class_labels):
        # 获取类别嵌入
        class_emb = self.class_embedding(class_labels)
        # 拼接潜在向量和类别嵌入
        z_combined = torch.cat([z, class_emb], dim=1)
        recon = self.decoder(z_combined)
        return recon
    
    def forward(self, x, class_labels):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z, class_labels)
        return recon_x, mu, logvar
    
    def generate(self, class_labels, num_samples=1):
        """从随机噪声生成草图"""
        with torch.no_grad():
            # 随机采样潜在向量
            z = torch.randn(num_samples, self.latent_dim).to(class_labels.device)
            generated = self.decode(z, class_labels)
            # 重塑为序列格式
            generated = generated.view(num_samples, self.seq_length, self.n_features)
        return generated

# ========== 3. 数据预处理 ==========
def preprocess_sequences(sequences):
    """预处理序列数据"""
    print("\n⚙️  预处理序列数据...")
    
    # 1. 归一化x, y坐标到[-1, 1]范围
    sequences_norm = sequences.copy()
    
    # 分别处理每个特征
    for i in range(sequences.shape[0]):
        # 归一化x坐标
        x_min, x_max = sequences[i, :, 0].min(), sequences[i, :, 0].max()
        if x_max - x_min > 1e-6:
            sequences_norm[i, :, 0] = 2 * (sequences[i, :, 0] - x_min) / (x_max - x_min) - 1
        else:
            sequences_norm[i, :, 0] = 0
        
        # 归一化y坐标
        y_min, y_max = sequences[i, :, 1].min(), sequences[i, :, 1].max()
        if y_max - y_min > 1e-6:
            sequences_norm[i, :, 1] = 2 * (sequences[i, :, 1] - y_min) / (y_max - y_min) - 1
        else:
            sequences_norm[i, :, 1] = 0
        
        # pen_state已经是0/1，保持原样
        # pressure归一化到[0, 1]
        if sequences.shape[2] > 3:
            p_min, p_max = sequences[i, :, 3].min(), sequences[i, :, 3].max()
            if p_max - p_min > 1e-6:
                sequences_norm[i, :, 3] = (sequences[i, :, 3] - p_min) / (p_max - p_min)
            else:
                sequences_norm[i, :, 3] = 0.5
    
    print(f"归一化后范围: x[{sequences_norm[:, :, 0].min():.2f}, {sequences_norm[:, :, 0].max():.2f}], "
          f"y[{sequences_norm[:, :, 1].min():.2f}, {sequences_norm[:, :, 1].max():.2f}]")
    
    return sequences_norm

# ========== 4. 数据集类 ==========
class CoordinateDataset(Dataset):
    def __init__(self, sequences, labels):
        """
        sequences: (n_samples, 100, 4)
        labels: (n_samples,)
        """
        # 展平序列数据
        self.sequences_flat = sequences.reshape(sequences.shape[0], -1)  # (n_samples, 400)
        self.labels = labels
        self.sequences_original = sequences  # 保存原始形状用于可视化
        
    def __len__(self):
        return len(self.sequences_flat)
    
    def __getitem__(self, idx):
        seq_flat = torch.FloatTensor(self.sequences_flat[idx])
        label = torch.LongTensor([self.labels[idx]]).squeeze()
        return seq_flat, label

# ========== 5. 可视化函数 ==========
def visualize_coordinate_samples(sequences, labels, categories, num_samples=5):
    """可视化坐标数据样本"""
    print("\n🖼️  可视化坐标数据样本...")
    
    fig, axes = plt.subplots(num_samples, 1, figsize=(10, 3*num_samples))
    if num_samples == 1:
        axes = [axes]
    
    indices = np.random.choice(len(sequences), num_samples, replace=False)
    
    for i, idx in enumerate(indices):
        ax = axes[i]
        seq = sequences[idx]
        label = labels[idx]
        
        # 提取坐标
        x = seq[:, 0]
        y = seq[:, 1]
        pen_state = seq[:, 2] if seq.shape[1] > 2 else np.ones_like(x)
        
        # 绘制轨迹
        current_line_x = []
        current_line_y = []
        
        for k in range(len(seq)):
            if pen_state[k] > 0.5:  # 笔落下
                current_line_x.append(x[k])
                current_line_y.append(y[k])
            else:  # 笔提起
                if current_line_x:
                    ax.plot(current_line_x, current_line_y, 'b-', linewidth=2, alpha=0.8)
                    current_line_x = []
                    current_line_y = []
        
        # 绘制最后一段
        if current_line_x:
            ax.plot(current_line_x, current_line_y, 'b-', linewidth=2, alpha=0.8)
        
        # 绘制点
        ax.scatter(x, y, c=range(len(seq)), cmap='viridis', s=10, alpha=0.6)
        
        category_name = categories[label]
        ax.set_title(f"类别: {category_name}", fontsize=12)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', 'box')
    
    plt.suptitle("坐标数据样本 (100个点，4个特征)", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'coordinate_samples.png'), 
                dpi=100, bbox_inches='tight')
    plt.show()
    
    print(f"✅ 坐标样本图片已保存: {config.RESULTS_DIR}/coordinate_samples.png")

# ========== 6. 训练VAE ==========
def train_vae_model():
    """训练VAE模型"""
    print("\n🚀 开始训练VAE模型...")
    
    # 加载数据
    sequences, labels, categories = load_coordinate_data()
    
    # 预处理数据
    sequences = preprocess_sequences(sequences)
    
    # 可视化样本
    visualize_coordinate_samples(sequences, labels, categories, num_samples=3)
    
    # 创建数据集
    dataset = CoordinateDataset(sequences, labels)
    dataloader = DataLoader(dataset, 
                          batch_size=config.GENERATION['batch_size'], 
                          shuffle=True)
    
    # 创建模型
    device = torch.device(config.DEVICE)
    seq_length = sequences.shape[1]
    n_features = sequences.shape[2]
    
    model = CoordinateVAE(
        seq_length=seq_length,
        n_features=n_features,
        latent_dim=config.GENERATION['latent_dim'],
        num_classes=len(categories)
    ).to(device)
    
    print(f"\n🤖 VAE模型信息:")
    print(f"   设备: {device}")
    print(f"   序列长度: {seq_length}")
    print(f"   特征数量: {n_features}")
    print(f"   输入维度: {seq_length * n_features}")
    print(f"   潜在维度: {config.GENERATION['latent_dim']}")
    print(f"   类别数: {len(categories)}")
    print(f"   参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), 
                          lr=config.GENERATION['learning_rate'],
                          weight_decay=1e-5)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=config.GENERATION['epochs']
    )
    
    # 训练
    print("\n📈 训练VAE...")
    losses = []
    recon_losses = []
    kl_losses = []
    
    for epoch in range(config.GENERATION['epochs']):
        model.train()
        total_loss = 0
        total_recon = 0
        total_kl = 0
        
        pbar = tqdm(dataloader, desc=f'VAE Epoch {epoch+1}/{config.GENERATION["epochs"]}')
        for seq_batch, label_batch in pbar:
            seq_batch, label_batch = seq_batch.to(device), label_batch.to(device)
            
            optimizer.zero_grad()
            recon_seq, mu, logvar = model(seq_batch, label_batch)
            
            # 计算损失
            recon_loss = nn.functional.mse_loss(recon_seq, seq_batch)
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            kl_loss = kl_loss / seq_batch.size(0)
            
            loss = recon_loss + 0.001 * kl_loss  # KL权重可以调整
            
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'recon': f'{recon_loss.item():.4f}',
                'kl': f'{kl_loss.item():.6f}'
            })
        
        # 计算平均损失
        avg_loss = total_loss / len(dataloader)
        avg_recon = total_recon / len(dataloader)
        avg_kl = total_kl / len(dataloader)
        
        losses.append(avg_loss)
        recon_losses.append(avg_recon)
        kl_losses.append(avg_kl)
        
        print(f"Epoch {epoch+1}: 总损失={avg_loss:.4f}, 重建损失={avg_recon:.4f}, KL损失={avg_kl:.6f}")
        
        # 学习率调度
        scheduler.step()
    
    # 保存模型
    model_info = {
        'model_state_dict': model.state_dict(),
        'categories': categories,
        'seq_length': seq_length,
        'n_features': n_features,
        'latent_dim': config.GENERATION['latent_dim'],
        'final_loss': avg_loss,
        'final_recon': avg_recon,
        'final_kl': avg_kl,
        'config': config.GENERATION
    }
    
    model_path = os.path.join(config.MODEL_SAVE_DIR, 'coordinate_vae_model.pth')
    torch.save(model_info, model_path)
    
    print(f"\n💾 VAE模型已保存: {model_path}")
    
    # 绘制训练曲线
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.plot(losses, 'b-')
    plt.xlabel('Epoch')
    plt.ylabel('Total Loss')
    plt.title('VAE Total Loss')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 2)
    plt.plot(recon_losses, 'r-')
    plt.xlabel('Epoch')
    plt.ylabel('Reconstruction Loss')
    plt.title('Reconstruction Loss')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 3)
    plt.plot(kl_losses, 'g-')
    plt.xlabel('Epoch')
    plt.ylabel('KL Loss')
    plt.title('KL Loss')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'vae_training_curves.png'), 
                dpi=100, bbox_inches='tight')
    plt.show()
    
    print(f"📈 VAE训练曲线已保存: {config.RESULTS_DIR}/vae_training_curves.png")
    
    return model, categories, seq_length, n_features

# ========== 主函数 ==========
def main():
    """主函数"""
    model, categories, seq_length, n_features = train_vae_model()
    
    print("\n" + "="*60)
    print("✅ VAE训练完成！")
    print(f"模型已保存: {config.MODEL_SAVE_DIR}/coordinate_vae_model.pth")
    print("下一步运行: python 5_generate_sketches.py")
    print("="*60)

if __name__ == "__main__":
    main()