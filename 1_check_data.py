"""
步骤1：检查数据结构 - PNG版本
"""
import os
import numpy as np
import glob
import matplotlib.pyplot as plt
from PIL import Image

print("="*60)
print("步骤1：检查QuickDraw数据结构（PNG版本）")
print("="*60)

# 数据路径
data_path = "./data/data_414k"
print(f"检查路径: {data_path}")

if not os.path.exists(data_path):
    print("❌ 错误：数据目录不存在")
    print(f"请确保数据在: {data_path}")
    exit()

# 检查目录结构
print("\n📁 目录结构:")
for item in os.listdir(data_path):
    item_path = os.path.join(data_path, item)
    if os.path.isdir(item_path):
        print(f"  📂 {item}/")
        for sub_item in os.listdir(item_path)[:3]:  # 只显示前3个
            sub_path = os.path.join(item_path, sub_item)
            if os.path.isdir(sub_path):
                print(f"    ├── {sub_item}/")

# 检查picture_files中的PNG文件
print("\n🔍 检查picture_files中的PNG文件:")
pic_path = os.path.join(data_path, "picture_files", "train")
if os.path.exists(pic_path):
    categories = os.listdir(pic_path)
    print(f"  找到 {len(categories)} 个类别")
    
    if categories:
        # 检查第一个类别
        sample_category = categories[0]
        category_path = os.path.join(pic_path, sample_category)
        
        # 查找PNG文件
        png_files = glob.glob(os.path.join(category_path, "*.png"))
        
        print(f"  示例类别 '{sample_category}':")
        print(f"    有 {len(png_files)} 个PNG文件")
        
        if png_files:
            # 加载前4个PNG文件
            plt.figure(figsize=(10, 5))
            
            for i in range(min(4, len(png_files))):
                try:
                    # 打开PNG图片
                    img = Image.open(png_files[i])
                    img_array = np.array(img)
                    
                    plt.subplot(1, 4, i+1)
                    plt.imshow(img_array, cmap='gray')
                    plt.title(f"样本 {i+1}")
                    plt.axis('off')
                    
                    print(f"    文件 {i+1}: 形状 {img_array.shape}, 模式 {img.mode}")
                    
                except Exception as e:
                    print(f"    ❌ 加载PNG失败: {e}")
                    plt.subplot(1, 4, i+1)
                    plt.text(0.5, 0.5, "加载失败", ha='center', va='center')
                    plt.axis('off')
            
            plt.suptitle(f"PNG样本 - 类别: {sample_category}")
            plt.tight_layout()
            plt.savefig('data_png_check.png', dpi=100)
            plt.show()
            print("    ✅ PNG样本图片已保存: data_png_check.png")
else:
    print("  ❌ picture_files/train 不存在")

# 检查coordinate_files
print("\n🔍 检查coordinate_files:")
coord_path = os.path.join(data_path, "coordinate_files", "train")
if os.path.exists(coord_path):
    categories = os.listdir(coord_path)[:5]  # 只显示前5个
    print(f"  示例类别: {categories}")
    
    if categories:
        category_path = os.path.join(coord_path, categories[0])
        npy_files = glob.glob(os.path.join(category_path, "*.npy"))
        if npy_files:
            try:
                data = np.load(npy_files[0])
                print(f"  坐标文件形状: {data.shape}")
            except:
                pass

# PNG文件统计
print("\n📊 PNG文件统计:")
pic_train_path = os.path.join(data_path, "picture_files", "train")
if os.path.exists(pic_train_path):
    total_png_files = 0
    for category in os.listdir(pic_train_path)[:10]:  # 只统计前10个类别
        category_path = os.path.join(pic_train_path, category)
        if os.path.isdir(category_path):
            png_files = glob.glob(os.path.join(category_path, "*.png"))
            total_png_files += len(png_files)
            if png_files:
                print(f"  {category}: {len(png_files)} 个PNG文件")
    
    print(f"\n  总计: {total_png_files} 个PNG文件（前10个类别）")

print("\n" + "="*60)
print("✅ 数据检查完成！")
print("如果看到PNG样本图片，说明数据加载正常。")
print("="*60)