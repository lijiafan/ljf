"""
步骤3：评估草图识别模型 - PNG版本
"""
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import glob
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from tqdm import tqdm
from PIL import Image
from config import config

print("="*60)
print("步骤3：评估PNG草图识别模型")
print("="*60)

# ========== 1. 加载PNG测试数据 ==========
def load_png_test_data(categories):
    """加载PNG测试数据"""
    print("📥 加载PNG测试数据...")
    
    # 确定测试数据路径
    if config.RECOGNITION['data_mode'] == 'picture':
        base_dir = os.path.join(config.QUICKDRAW_414K_PATH, "picture_files", "test")
    else:
        base_dir = os.path.join(config.QUICKDRAW_414K_PATH, "coordinate_files", "test")
    
    print(f"PNG测试数据目录: {base_dir}")
    
    if not os.path.exists(base_dir):
        print(f"❌ 错误：测试目录不存在 {base_dir}")
        return None, None
    
    all_images = []
    all_labels = []
    
    for label_idx, category in enumerate(categories):
        category_dir = os.path.join(base_dir, category)
        
        if not os.path.exists(category_dir):
            print(f"⚠️  警告: 测试类别 {category} 不存在")
            continue
        
        # 查找PNG文件
        png_files = glob.glob(os.path.join(category_dir, "*.png"))
        
        if not png_files:
            print(f"⚠️  警告: 测试类别 {category} 没有PNG文件")
            continue
        
        category_images = []
        
        for png_file in png_files[:20]:  # 每个类别最多20个测试样本
            try:
                # 打开PNG图片
                img = Image.open(png_file)
                
                # 转换为灰度图
                if img.mode != 'L':
                    img = img.convert('L')
                
                # 调整大小到28x28
                img = img.resize((28, 28), Image.Resampling.LANCZOS)
                img_array = np.array(img)
                
                # 归一化
                img_array = img_array.astype(np.float32) / 255.0
                
                category_images.append(img_array)
                
            except Exception as e:
                print(f"  加载PNG失败 {os.path.basename(png_file)}: {e}")
        
        if category_images:
            class_data = np.array(category_images)
            class_labels = np.full(len(class_data), label_idx)
            
            all_images.append(class_data)
            all_labels.append(class_labels)
            
            print(f"  ✅ {category}: {len(class_data)} 个PNG测试样本")
    
    if not all_images:
        print("❌ 错误：没有加载到PNG测试数据")
        return None, None
    
    images = np.concatenate(all_images, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    
    print(f"\n✅ PNG测试数据加载完成:")
    print(f"   总测试样本: {len(images)}")
    
    return images, labels

# ========== 2. PNG数据集类 ==========
class PNGTestDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = torch.FloatTensor(self.images[idx]).unsqueeze(0)  # [1, 28, 28]
        label = torch.LongTensor([self.labels[idx]]).squeeze()
        return img, label

# ========== 3. PNG模型定义 ==========
class SimplePNGCNN(nn.Module):
    """与训练时相同的PNG模型结构"""
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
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

# ========== 4. 评估PNG模型 ==========
def evaluate_png_model():
    """评估PNG模型"""
    print("\n🔍 加载训练好的PNG模型...")
    
    # 加载模型
    model_path = os.path.join(config.MODEL_SAVE_DIR, 'png_sketch_model.pth')
    
    if not os.path.exists(model_path):
        print(f"❌ 错误：找不到PNG模型文件 {model_path}")
        print("请先运行步骤2训练PNG模型")
        return None, None
    
    checkpoint = torch.load(model_path, map_location=config.DEVICE)
    categories = checkpoint['categories']
    num_classes = checkpoint['num_classes']
    val_acc = checkpoint.get('val_acc', 0)
    
    print(f"加载PNG模型: {len(categories)} 个类别")
    print(f"训练验证准确率: {val_acc:.2f}%")
    print(f"数据类型: {checkpoint.get('data_type', 'PNG')}")
    
    # 创建模型
    device = torch.device(config.DEVICE)
    model = SimplePNGCNN(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 加载PNG测试数据
    test_images, test_labels = load_png_test_data(categories)
    if test_images is None:
        return None, None
    
    # 创建测试数据集
    test_dataset = PNGTestDataset(test_images, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # 进行预测
    print("\n🧪 进行PNG预测...")
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='PNG预测中'):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # 计算准确率
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    print(f"\n🎯 PNG测试准确率: {accuracy * 100:.2f}%")
    
    # 混淆矩阵
    print("\n📊 生成PNG混淆矩阵...")
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=categories,
                yticklabels=categories)
    plt.title(f'PNG Confusion Matrix (Accuracy: {accuracy*100:.2f}%)')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'png_confusion_matrix.png'), 
                dpi=100, bbox_inches='tight')
    plt.show()
    
    print(f"✅ PNG混淆矩阵已保存: {config.RESULTS_DIR}/png_confusion_matrix.png")
    
    # 每个类别的准确率
    print("\n📋 每个PNG类别准确率:")
    print("-" * 40)
    
    class_accuracies = []
    for i, category in enumerate(categories):
        idx = np.array(all_labels) == i
        if idx.sum() > 0:
            acc = np.mean(np.array(all_preds)[idx] == i)
            class_accuracies.append((category, acc * 100, idx.sum()))
    
    # 排序显示
    class_accuracies.sort(key=lambda x: x[1], reverse=True)
    
    print("最好的5个PNG类别:")
    for name, acc, count in class_accuracies[:5]:
        print(f"  {name:15s}: {acc:6.2f}% ({count} samples)")
    
    print("\n最差的5个PNG类别:")
    for name, acc, count in class_accuracies[-5:]:
        print(f"  {name:15s}: {acc:6.2f}% ({count} samples)")
    
    # 可视化PNG预测结果
    print("\n🖼️  可视化PNG预测结果...")
    visualize_png_predictions(test_images[:16], test_labels[:16], 
                             all_preds[:16], categories)
    
    return accuracy, class_accuracies

# ========== 5. 可视化PNG预测 ==========
def visualize_png_predictions(images, true_labels, pred_labels, categories):
    """可视化PNG预测结果"""
    plt.figure(figsize=(12, 12))
    
    for i in range(min(16, len(images))):
        plt.subplot(4, 4, i+1)
        
        img = images[i]
        true_label = true_labels[i]
        pred_label = pred_labels[i]
        
        plt.imshow(img, cmap='gray')
        
        true_name = categories[true_label]
        pred_name = categories[pred_label]
        
        color = 'green' if true_label == pred_label else 'red'
        plt.title(f"True: {true_name}\nPred: {pred_name}", 
                 color=color, fontsize=8)
        plt.axis('off')
    
    plt.suptitle("PNG模型预测结果 (绿色=正确, 红色=错误)", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'png_predictions.png'), 
                dpi=100, bbox_inches='tight')
    plt.show()
    
    print(f"✅ PNG预测结果已保存: {config.RESULTS_DIR}/png_predictions.png")

# ========== 主函数 ==========
def main():
    """主函数"""
    accuracy, class_accuracies = evaluate_png_model()
    
    if accuracy is not None:
        print("\n" + "="*60)
        print("✅ PNG模型评估完成！")
        print(f"最终PNG测试准确率: {accuracy * 100:.2f}%")
        print("="*60)

if __name__ == "__main__":
    main()