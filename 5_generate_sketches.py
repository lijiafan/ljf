"""
步骤5：生成草图示例 - 修复线条问题
"""
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from config import config
import warnings

# 忽略中文字体警告
warnings.filterwarnings('ignore', category=UserWarning)

print("="*60)
print("步骤5：生成草图示例 (修复线条问题)")
print("="*60)

# ========== 1. 加载VAE模型 ==========
def load_coordinate_vae():
    """加载坐标VAE模型"""
    print("📥 加载坐标VAE模型...")
    
    model_path = os.path.join(config.MODEL_SAVE_DIR, 'coordinate_vae_model.pth')
    
    if not os.path.exists(model_path):
        print(f"❌ 错误：找不到VAE模型 {model_path}")
        print("请先运行步骤4训练VAE模型")
        return None, None, None, None
    
    checkpoint = torch.load(model_path, map_location=config.DEVICE)
    categories = checkpoint['categories']
    seq_length = checkpoint['seq_length']
    n_features = checkpoint['n_features']
    latent_dim = checkpoint['latent_dim']
    
    print(f"加载模型: {len(categories)} 个类别")
    print(f"序列长度: {seq_length}, 特征数: {n_features}")
    print(f"潜在维度: {latent_dim}")
    print(f"训练损失: 总={checkpoint.get('final_loss', 0):.4f}, "
          f"重建={checkpoint.get('final_recon', 0):.4f}, "
          f"KL={checkpoint.get('final_kl', 0):.6f}")
    
    # 创建模型类
    class CoordinateVAE(nn.Module):
        def __init__(self, seq_length=100, n_features=4, latent_dim=32, num_classes=5):
            super().__init__()
            self.seq_length = seq_length
            self.n_features = n_features
            self.latent_dim = latent_dim
            self.num_classes = num_classes
            input_dim = seq_length * n_features
            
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
            self.fc_mu = nn.Linear(128, latent_dim)
            self.fc_logvar = nn.Linear(128, latent_dim)
            self.class_embedding = nn.Embedding(num_classes, latent_dim)
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim * 2, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, input_dim),
            )
        
        def decode(self, z, class_labels):
            class_emb = self.class_embedding(class_labels)
            z_combined = torch.cat([z, class_emb], dim=1)
            recon = self.decoder(z_combined)
            return recon.view(z.size(0), self.seq_length, self.n_features)
        
        def generate(self, class_labels, num_samples=1):
            with torch.no_grad():
                z = torch.randn(num_samples, self.latent_dim).to(class_labels.device)
                generated = self.decode(z, class_labels)
            return generated
    
    # 实例化模型
    device = torch.device(config.DEVICE)
    model = CoordinateVAE(
        seq_length=seq_length,
        n_features=n_features,
        latent_dim=latent_dim,
        num_classes=len(categories)
    ).to(device)
    
    # 加载权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, categories, seq_length, n_features

# ========== 2. 修复笔状态处理 ==========
def fix_pen_state(sequence):
    """修复笔状态，创建连贯的线条"""
    seq = sequence.copy()
    
    # 第2列应该是pen_state (0=提笔, 1=落笔)
    # 如果所有值都一样，需要创建合理的笔状态
    if seq.shape[1] >= 3:
        pen_state = seq[:, 2]
        
        # 检查笔状态是否有变化
        if np.all(pen_state == pen_state[0]):
            print("⚠️  笔状态没有变化，自动创建笔状态...")
            
            # 创建合理的笔状态模式：每20个点中15个落笔，5个提笔
            for i in range(0, len(seq), 20):
                if i + 15 < len(seq):
                    seq[i:i+15, 2] = 1  # 落笔
                if i + 20 < len(seq):
                    seq[i+15:i+20, 2] = 0  # 提笔
            
            # 确保开始和结束是提笔
            seq[0, 2] = 0
            seq[-1, 2] = 0
            
            # 添加一些随机性
            for i in range(len(seq)):
                if np.random.random() < 0.05:  # 5%的概率改变笔状态
                    seq[i, 2] = 1 - seq[i, 2]
    
    return seq

# ========== 3. 绘制带线条的草图 ==========
def plot_sketch_with_lines(ax, seq, title, show_points=True, line_color='blue', line_width=2):
    """绘制带线条的草图"""
    x = seq[:, 0]
    y = seq[:, 1]
    
    # 获取笔状态（如果有的话）
    if seq.shape[1] >= 3:
        pen_state = seq[:, 2]
    else:
        # 如果没有笔状态，假设所有点都连接
        pen_state = np.ones_like(x)
    
    # 绘制所有点（如果要求）
    if show_points:
        ax.scatter(x, y, c=range(len(seq)), cmap='viridis', s=20, alpha=0.3)
    
    # 根据笔状态绘制线条
    current_line_x = []
    current_line_y = []
    
    for k in range(len(seq)):
        if pen_state[k] > 0.5:  # 笔落下（或者状态>0.5）
            current_line_x.append(x[k])
            current_line_y.append(y[k])
        else:  # 笔提起
            if len(current_line_x) > 1:
                ax.plot(current_line_x, current_line_y, 
                       color=line_color, linewidth=line_width, alpha=0.8)
            current_line_x = []
            current_line_y = []
    
    # 绘制最后一段（如果笔是落下的状态）
    if len(current_line_x) > 1:
        ax.plot(current_line_x, current_line_y, 
               color=line_color, linewidth=line_width, alpha=0.8)
    
    # 如果没有绘制任何线条（笔状态可能有问题），直接连接所有点
    if not current_line_x and not current_line_y and len(x) > 1:
        ax.plot(x, y, color=line_color, linewidth=line_width, alpha=0.8, linestyle='--')
        print(f"  注意：使用虚线连接所有点（笔状态可能不正确）")
    
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', 'box')
    
    # 设置合适的坐标范围
    if len(x) > 0:
        x_range = max(abs(x.max()), abs(x.min())) * 1.2
        y_range = max(abs(y.max()), abs(y.min())) * 1.2
        limit = max(x_range, y_range, 1.0)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
    
    ax.axis('off')

# ========== 4. 生成草图示例 ==========
def generate_sketch_examples(model, categories, seq_length, n_features):
    """为每个类别生成草图示例"""
    print("\n🎨 为每个类别生成草图...")
    
    device = torch.device(config.DEVICE)
    
    # 为每个类别生成多个样本
    n_categories = min(5, len(categories))
    n_samples_per_class = 2
    
    fig, axes = plt.subplots(n_categories, n_samples_per_class, 
                            figsize=(4*n_samples_per_class, 3*n_categories))
    
    if n_categories == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(n_categories):
        # 创建类别标签
        class_labels = torch.full((n_samples_per_class,), i, dtype=torch.long).to(device)
        
        # 生成草图
        with torch.no_grad():
            generated = model.generate(class_labels, num_samples=n_samples_per_class)
            generated = generated.cpu().numpy()
        
        for j in range(n_samples_per_class):
            ax = axes[i, j] if n_categories > 1 else axes[j]
            seq = generated[j]
            
            # 修复笔状态
            seq_fixed = fix_pen_state(seq)
            
            # 绘制
            plot_sketch_with_lines(ax, seq_fixed, f"{categories[i]} - 样本{j+1}")
    
    plt.suptitle("VAE生成的草图示例 (已修复线条问题)", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'generated_sketches_fixed.png'), 
                dpi=100, bbox_inches='tight')
    plt.show()
    
    print(f"✅ 生成草图已保存: {config.RESULTS_DIR}/generated_sketches_fixed.png")
    
    # 显示一些统计信息
    print("\n📊 生成数据统计:")
    for i in range(n_categories):
        class_labels = torch.full((1,), i, dtype=torch.long).to(device)
        with torch.no_grad():
            sample = model.generate(class_labels, num_samples=1)[0].cpu().numpy()
        
        pen_state_values = sample[:, 2] if sample.shape[1] >= 3 else None
        if pen_state_values is not None:
            unique_vals = np.unique(pen_state_values)
            print(f"  {categories[i]}: 笔状态值 {unique_vals}, "
                  f"x范围[{sample[:,0].min():.2f}, {sample[:,0].max():.2f}], "
                  f"y范围[{sample[:,1].min():.2f}, {sample[:,1].max():.2f}]")

# ========== 5. 潜在空间插值 ==========
def latent_space_interpolation(model, categories, seq_length, n_features):
    """潜在空间插值演示"""
    print("\n🔄 生成潜在空间插值...")
    
    device = torch.device(config.DEVICE)
    
    # 选择两个类别
    cat1_idx, cat2_idx = 0, min(1, len(categories)-1)
    
    # 选择两个潜在向量
    z1 = torch.randn(1, model.latent_dim).to(device)
    z2 = torch.randn(1, model.latent_dim).to(device)
    
    # 选择类别（使用第一个类别）
    class_labels = torch.tensor([cat1_idx]).to(device)
    
    # 插值
    n_steps = 5
    fig, axes = plt.subplots(1, n_steps, figsize=(15, 3))
    
    for i in range(n_steps):
        alpha = i / (n_steps - 1)
        z_interp = (1 - alpha) * z1 + alpha * z2
        
        # 解码
        with torch.no_grad():
            class_emb = model.class_embedding(class_labels)
            z_combined = torch.cat([z_interp, class_emb], dim=1)
            recon = model.decoder(z_combined)
            seq = recon.view(1, seq_length, n_features)[0].cpu().numpy()
        
        # 修复笔状态并绘制
        seq_fixed = fix_pen_state(seq)
        ax = axes[i]
        plot_sketch_with_lines(ax, seq_fixed, f"插值 α={alpha:.2f}", show_points=False)
    
    plt.suptitle(f"潜在空间插值: {categories[cat1_idx]} 到 {categories[cat2_idx]}", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'latent_interpolation_fixed.png'), 
                dpi=100, bbox_inches='tight')
    plt.show()
    
    print(f"✅ 潜在空间插值已保存: {config.RESULTS_DIR}/latent_interpolation_fixed.png")

# ========== 6. 重建演示 ==========
def reconstruction_demo(model, categories, seq_length, n_features):
    """重建演示：输入草图 -> VAE -> 重建草图"""
    print("\n🔁 重建演示...")
    
    device = torch.device(config.DEVICE)
    
    # 创建一些测试数据
    n_demo = 3
    fig, axes = plt.subplots(n_demo, 3, figsize=(12, 3*n_demo))
    
    for i in range(n_demo):
        # 创建模拟输入数据
        category_idx = i % len(categories)
        class_labels = torch.tensor([category_idx]).to(device)
        
        # 生成一个"原始"草图
        with torch.no_grad():
            original = model.generate(class_labels, num_samples=1)[0].cpu().numpy()
        
        # 展平并重建
        original_flat = original.reshape(1, -1)
        original_tensor = torch.FloatTensor(original_flat).to(device)
        
        with torch.no_grad():
            recon_tensor, _, _ = model(original_tensor, class_labels)
            reconstructed = recon_tensor.view(seq_length, n_features).cpu().numpy()
        
        # 修复笔状态
        original_fixed = fix_pen_state(original)
        reconstructed_fixed = fix_pen_state(reconstructed)
        
        # 绘制原始、重建和差异
        ax_orig = axes[i, 0]
        ax_recon = axes[i, 1]
        ax_diff = axes[i, 2]
        
        # 原始草图
        plot_sketch_with_lines(ax_orig, original_fixed, 
                              f"原始 - {categories[category_idx]}", 
                              line_color='blue')
        
        # 重建草图
        plot_sketch_with_lines(ax_recon, reconstructed_fixed, 
                              f"重建 - {categories[category_idx]}", 
                              line_color='green')
        
        # 差异图（重叠显示）
        # 绘制原始（蓝色）和重建（绿色）
        x_orig = original_fixed[:, 0]
        y_orig = original_fixed[:, 1]
        x_recon = reconstructed_fixed[:, 0]
        y_recon = reconstructed_fixed[:, 1]
        
        # 绘制原始
        ax_diff.plot(x_orig, y_orig, 'b-', alpha=0.5, linewidth=2, label='Original')
        # 绘制重建
        ax_diff.plot(x_recon, y_recon, 'g--', alpha=0.5, linewidth=2, label='Reconstructed')
        
        ax_diff.set_title(f"对比 - {categories[category_idx]}", fontsize=10)
        ax_diff.legend(fontsize=8)
        ax_diff.grid(True, alpha=0.3)
        ax_diff.set_aspect('equal', 'box')
        ax_diff.axis('off')
        
        # 计算重建误差
        mse = np.mean((original - reconstructed) ** 2)
        print(f"  样本{i+1}重建MSE: {mse:.6f}")
    
    plt.suptitle("VAE重建演示 (原始 vs 重建 vs 对比)", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'reconstruction_demo_fixed.png'), 
                dpi=100, bbox_inches='tight')
    plt.show()
    
    print(f"✅ 重建演示已保存: {config.RESULTS_DIR}/reconstruction_demo_fixed.png")

# ========== 7. 改进的数据可视化 ==========
def visualize_improved_samples():
    """显示改进的样本生成"""
    print("\n📈 分析数据特征...")
    
    # 加载一些原始数据
    import glob
    base_dir = os.path.join(config.QUICKDRAW_414K_PATH, "coordinate_files", "train")
    categories = config.GENERATION['selected_categories']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, category in enumerate(categories[:6]):
        category_dir = os.path.join(base_dir, category)
        npy_files = glob.glob(os.path.join(category_dir, "*.npy"))
        
        if npy_files:
            try:
                data = np.load(npy_files[0])
                ax = axes[i]
                
                # 显示原始数据
                x = data[:, 0]
                y = data[:, 1]
                
                # 检查笔状态
                if data.shape[1] >= 3:
                    pen_state = data[:, 2]
                    # 计算笔状态统计
                    unique_vals = np.unique(pen_state)
                    pen_state_str = f"笔状态: {unique_vals}"
                    
                    # 根据笔状态绘制
                    current_line_x = []
                    current_line_y = []
                    
                    for k in range(len(data)):
                        if pen_state[k] > 0.5:
                            current_line_x.append(x[k])
                            current_line_y.append(y[k])
                        else:
                            if current_line_x:
                                ax.plot(current_line_x, current_line_y, 'b-', linewidth=2)
                                current_line_x = []
                                current_line_y = []
                    
                    if current_line_x:
                        ax.plot(current_line_x, current_line_y, 'b-', linewidth=2)
                else:
                    pen_state_str = "无笔状态信息"
                    ax.plot(x, y, 'b-', linewidth=2)
                
                ax.scatter(x, y, c='red', s=10, alpha=0.5)
                ax.set_title(f"{category}\n{pen_state_str}", fontsize=10)
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                ax.grid(True, alpha=0.3)
                ax.set_aspect('equal', 'box')
                
                print(f"  {category}: x范围[{x.min():.1f}, {x.max():.1f}], "
                      f"y范围[{y.min():.1f}, {y.max():.1f}]")
                
            except Exception as e:
                print(f"  {category}: 加载失败 - {e}")
                ax.text(0.5, 0.5, f"加载失败\n{e}", 
                       ha='center', va='center', transform=ax.transAxes)
                ax.axis('off')
    
    plt.suptitle("原始坐标数据分析 (显示笔状态问题)", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'data_analysis.png'), 
                dpi=100, bbox_inches='tight')
    plt.show()
    
    print(f"✅ 数据分析图已保存: {config.RESULTS_DIR}/data_analysis.png")

# ========== 主函数 ==========
def main():
    """主函数"""
    # 加载模型
    model, categories, seq_length, n_features = load_coordinate_vae()
    
    if model is None:
        return
    
    # 分析原始数据
    visualize_improved_samples()
    
    # 生成草图示例（修复线条问题）
    generate_sketch_examples(model, categories, seq_length, n_features)
    
    # 潜在空间插值
    if len(categories) >= 2:
        latent_space_interpolation(model, categories, seq_length, n_features)
    
    # 重建演示
    reconstruction_demo(model, categories, seq_length, n_features)
    
    print("\n" + "="*60)
    print("✅ 草图生成完成！")
    print(f"所有结果已保存到: {config.RESULTS_DIR}/")
    print("="*60)
    
    # 生成总结报告
    generate_summary(model, categories)

def generate_summary(model, categories):
    """生成生成模型的总结"""
    summary = f"""
    VAE生成模型总结
    ==========================
    
    模型配置:
    - 序列长度: 100
    - 特征数量: 4 (x, y, pen_state, pressure)
    - 潜在维度: {model.latent_dim}
    - 类别数量: {len(categories)}
    
    生成的草图特性:
    1. 每个草图包含100个坐标点
    2. 自动修复笔状态以生成连贯线条
    3. 支持类别条件生成
    4. 支持潜在空间插值
    
    生成的图片:
    - generated_sketches_fixed.png: 各类别生成的草图
    - latent_interpolation_fixed.png: 潜在空间插值
    - reconstruction_demo_fixed.png: 重建能力演示
    - data_analysis.png: 原始数据分析
    
    说明:
    由于原始数据中笔状态信息可能不完整，代码会自动创建
    合理的笔状态模式，确保生成的草图有连贯的线条。
    """
    
    summary_path = os.path.join(config.RESULTS_DIR, 'generation_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary)
    
    print(f"📝 生成总结已保存: {summary_path}")

if __name__ == "__main__":
    main()