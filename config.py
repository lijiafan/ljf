"""
配置文件
"""
import torch

class Config:
    # ========== 数据路径 ==========
    DATA_ROOT = "./data"
    QUICKDRAW_414K_PATH = f"{DATA_ROOT}/data_414k"
    QUICKDRAW_GEN_PATH = f"{DATA_ROOT}/data_generation"
    
    # ========== 识别任务配置 ==========
    RECOGNITION = {
        'batch_size': 32,  # 减小batch size，因为PNG文件可能较大
        'learning_rate': 0.001,
        'epochs': 10,  # PNG训练可能更快
        'num_classes': 10,  # 先训练10个类别
        'data_mode': 'picture',  # 使用PNG图片
        'max_samples_per_class': 1000,
        'image_size': (28, 28),  # PNG图片大小
    }
    
    # ========== 生成任务配置 ==========
    GENERATION = {
        'selected_categories': ['cat', 'dog', 'house', 'car', 'tree'],
        'num_categories': 5,
        'batch_size': 16,
        'learning_rate': 0.0005,
        'epochs': 8,
        'latent_dim': 32,
    }
    
    # ========== 实验路径 ==========
    EXPERIMENT_DIR = "./experiments"
    MODEL_SAVE_DIR = f"{EXPERIMENT_DIR}/models"
    LOG_DIR = f"{EXPERIMENT_DIR}/logs"
    RESULTS_DIR = f"{EXPERIMENT_DIR}/results"
    
    # ========== 设备配置 ==========
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 创建配置实例
config = Config()