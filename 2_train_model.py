"""
步骤2：训练草图识别模型 - PNG版本
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import glob
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import random
from PIL import Image
from config import config

print("="*60)
print("步骤2：训练草图识别模型（PNG版本）")
print("="*60)

# 创建目录
os.makedirs(config.MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(config.RESULTS_DIR, exist_ok=True)

# ========== 1. PNG数据加载函数 ==========
def load_png_data():
    """加载PNG图片数据"""
    print("📥 加载PNG数据...")
    
    # 确定数据路径
    if config.RECOGNITION['data_mode'] == 'picture':
        base_dir = os.path.join(config.QUICKDRAW_414K_PATH, "picture_files", "train")
    else:
        base_dir = os.path.join(config.QUICKDRAW_414K_PATH, "coordinate_files", "train")
    
    print(f"PNG数据目录: {base_dir}")
    
    if not os.path.exists(base_dir):
        print(f"❌ 错误：目录不存在 {base_dir}")
        return None, None, None
    
    # 获取所有类别
    all_categories = [d for d in os.listdir(base_dir) 
                     if os.path.isdir(os.path.join(base_dir, d))]
    all_categories = sorted(all_categories)
    
    print(f"找到 {len(all_categories)} 个类别")
    
    # 选择指定数量的类别
    num_classes = min(config.RECOGNITION['num_classes'], len(all_categories))
    categories = random.sample(all_categories, num_classes)
    
    print(f"随机选择 {len(categories)} 个类别进行训练")
    print(f"类别: {categories}")
    
    all_images = []
    all_labels = []
    
    for label_idx, category in enumerate(categories):
        category_dir = os.path.join(base_dir, category)
        
        # 查找PNG文件
        png_files = glob.glob(os.path.join(category_dir, "*.png"))
        
        if not png_files:
            print(f"⚠️  警告: {category} 没有PNG文件")
            continue
        
        category_images = []
        
        for png_file in png_files[:config.RECOGNITION['max_samples_per_class']]:
            try:
                # 打开PNG图片
                img = Image.open(png_file)
                
                # 转换为灰度图
                if img.mode != 'L':
                    img = img.convert('L')
                
                # 转换为numpy数组
                img_array = np.array(img)
                
                # 调整大小到28x28（如果需要）
                if img_array.shape != (28, 28):
                    img = img.resize((28, 28), Image.Resampling.LANCZOS)
                    img_array = np.array(img)
                
                # 归一化到 [0, 1]
                img_array = img_array.astype(np.float32) / 255.0
                
                category_images.append(img_array)
                
            except Exception as e:
                print(f"  加载PNG失败 {os.path.basename(png_file)}: {e}")
        
        if category_images:
            class_data = np.array(category_images)  # (n_samples, 28, 28)
            class_labels = np.full(len(class_data), label_idx)
            
            all_images.append(class_data)
            all_labels.append(class_labels)
            
            print(f"  ✅ {category}: {len(class_data)} 个PNG样本")
        else:
            print(f"  ❌ {category}: 0 个PNG样本")
    
    if not all_images:
        print("❌ 错误：没有加载到任何PNG数据")
        return None, None, None
    
    # 合并所有数据
    images = np.concatenate(all_images, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    
    print(f"\n✅ PNG数据加载完成:")
    print(f"   总样本数: {len(images)}")
    print(f"   类别数: {len(categories)}")
    print(f"   图像形状: {images.shape}")
    
    return images, labels, categories

# ========== 2. 数据集类 ==========
class PNGSketchDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]
        
        # 转换为tensor
        img_tensor = torch.FloatTensor(img).unsqueeze(0)  # 添加通道维度 [1, 28, 28]
        
        # 数据增强（可选）
        if self.transform:
            img_tensor = self.transform(img_tensor)
        
        label_tensor = torch.LongTensor([label]).squeeze()
        return img_tensor, label_tensor

# ========== 3. 简单的数据增强 ==========
class SimpleAugmentation:
    @staticmethod
    def random_rotation(tensor, max_angle=15):
        """随机旋转"""
        import torchvision.transforms.functional as F
        angle = random.uniform(-max_angle, max_angle)
        return F.rotate(tensor, angle)
    
    @staticmethod
    def random_shift(tensor, max_shift=2):
        """随机平移"""
        import torch.nn.functional as F
        dx = random.randint(-max_shift, max_shift)
        dy = random.randint(-max_shift, max_shift)
        return F.pad(tensor, (dx, -dx, dy, -dy)) if dx != 0 or dy != 0 else tensor

# ========== 4. 模型定义 ==========
class SimplePNGCNN(nn.Module):
    """简单的PNG草图识别CNN"""
    def __init__(self, num_classes):
        super().__init__()
        
        self.features = nn.Sequential(
            # 输入: [batch, 1, 28, 28]
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x14x14
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x7x7
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64x3x3
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3 * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ========== 5. 可视化PNG数据样本 ==========
def visualize_png_samples(images, labels, categories, num_samples=16):
    """可视化PNG数据样本"""
    print("\n🖼️  可视化PNG数据样本...")
    
    plt.figure(figsize=(12, 12))
    
    # 随机选择样本
    indices = np.random.choice(len(images), num_samples, replace=False)
    
    for i, idx in enumerate(indices):
        plt.subplot(4, 4, i+1)
        
        img = images[idx]
        label = labels[idx]
        
        plt.imshow(img, cmap='gray')
        category_name = categories[label]
        plt.title(f"{category_name}", fontsize=9)
        plt.axis('off')
    
    plt.suptitle("PNG训练数据样本", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'png_data_samples.png'), 
                dpi=100, bbox_inches='tight')
    plt.show()
    
    print(f"✅ PNG数据样本图片已保存: {config.RESULTS_DIR}/png_data_samples.png")

# ========== 6. 训练函数 ==========
def train_png_model():
    """训练PNG草图识别模型"""
    print("\n🚀 开始训练PNG模型...")
    
    # 加载PNG数据
    images, labels, categories = load_png_data()
    if images is None:
        return None, None
    
    # 可视化样本
    visualize_png_samples(images, labels, categories)
    
    # 分割数据集
    print("\n📊 分割数据集...")
    X_train, X_val, y_train, y_val = train_test_split(
        images, labels, 
        test_size=0.2, 
        stratify=labels,
        random_state=42
    )
    
    print(f"训练集: {len(X_train)} 个样本")
    print(f"验证集: {len(X_val)} 个样本")
    
    # 创建数据加载器
    train_dataset = PNGSketchDataset(X_train, y_train)
    val_dataset = PNGSketchDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, 
                            batch_size=config.RECOGNITION['batch_size'], 
                            shuffle=True)
    val_loader = DataLoader(val_dataset, 
                          batch_size=config.RECOGNITION['batch_size'], 
                          shuffle=False)
    
    # 创建模型
    device = torch.device(config.DEVICE)
    model = SimplePNGCNN(num_classes=len(categories)).to(device)
    
    print(f"\n🤖 PNG模型信息:")
    print(f"   设备: {device}")
    print(f"   参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.RECOGNITION['learning_rate'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    
    # 训练
    print("\n📈 开始训练PNG模型...")
    best_val_acc = 0.0
    train_losses = []
    val_accuracies = []
    
    for epoch in range(config.RECOGNITION['epochs']):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'PNG Epoch {epoch+1}/{config.RECOGNITION["epochs"]}')
        for images_batch, labels_batch in pbar:
            images_batch, labels_batch = images_batch.to(device), labels_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(images_batch)
            loss = criterion(outputs, labels_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels_batch.size(0)
            train_correct += predicted.eq(labels_batch).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*train_correct/train_total:.2f}%'
            })
        
        # 验证阶段
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images_batch, labels_batch in val_loader:
                images_batch, labels_batch = images_batch.to(device), labels_batch.to(device)
                outputs = model(images_batch)
                _, predicted = outputs.max(1)
                val_total += labels_batch.size(0)
                val_correct += predicted.eq(labels_batch).sum().item()
        
        # 计算指标
        avg_train_loss = train_loss / len(train_loader)
        train_acc = 100. * train_correct / train_total
        val_acc = 100. * val_correct / val_total
        
        train_losses.append(avg_train_loss)
        val_accuracies.append(val_acc)
        
        print(f"PNG Epoch {epoch+1}: 训练准确率: {train_acc:.2f}%, 验证准确率: {val_acc:.2f}%")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
            model_info = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'categories': categories,
                'num_classes': len(categories),
                'data_type': 'PNG',
                'config': config.RECOGNITION
            }
            
            model_path = os.path.join(config.MODEL_SAVE_DIR, 'png_sketch_model.pth')
            torch.save(model_info, model_path)
            print(f"  💾 保存最佳PNG模型: {val_acc:.2f}%")
        
        # 学习率调整
        scheduler.step()
    
    # 绘制训练曲线
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, 'b-')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('PNG Training Loss')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, 'r-')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('PNG Validation Accuracy')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'png_training_curves.png'), 
                dpi=100, bbox_inches='tight')
    plt.show()
    
    print(f"📈 PNG训练曲线已保存: {config.RESULTS_DIR}/png_training_curves.png")
    
    return model, categories

# ========== 主函数 ==========
def main():
    """主函数"""
    # 训练PNG模型
    model, categories = train_png_model()
    
    if model is not None:
        print("\n" + "="*60)
        print("✅ PNG模型训练完成！")
        print(f"模型已保存: {config.MODEL_SAVE_DIR}/png_sketch_model.pth")
        print(f"结果已保存: {config.RESULTS_DIR}/")
        print("="*60)

if __name__ == "__main__":
    main()