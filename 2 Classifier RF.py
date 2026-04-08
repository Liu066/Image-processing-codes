import os
import numpy as np
import pandas as pd
from osgeo import gdal
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from tqdm import tqdm
import time
import gc

def load_image(image_path):
    """加载整个影像数据"""
    dataset = gdal.Open(image_path)
    width = dataset.RasterXSize
    height = dataset.RasterYSize
    bands_count = dataset.RasterCount
    
    # 初始化结果数组
    image_data = np.empty((height, width, bands_count), dtype=np.float32)
    
    # 读取所有波段
    for b in range(1, bands_count + 1):
        band = dataset.GetRasterBand(b)
        image_data[:, :, b-1] = band.ReadAsArray().astype(np.float32)
    
    return image_data, dataset

def load_samples(train_sample_path, mask_path, val_sample_path):
    """加载训练样本、掩膜和验证样本"""
    train_sample_ds = gdal.Open(train_sample_path)
    train_samples = train_sample_ds.GetRasterBand(1).ReadAsArray()
    
    mask_ds = gdal.Open(mask_path)
    mask = mask_ds.GetRasterBand(1).ReadAsArray()
    
    val_sample_ds = gdal.Open(val_sample_path)
    val_samples = val_sample_ds.GetRasterBand(1).ReadAsArray()
    
    return train_samples, mask, val_samples

def prepare_data(image_data, samples, mask):
    """准备数据"""
    valid_pixels = (samples > 0) & (mask > 0)
    X = image_data[valid_pixels]
    y = samples[valid_pixels]
    return X, y

def evaluate_rf(X_train, y_train, X_val, y_val, n_trees=100, max_samples=0.632, max_features='sqrt'):
    """评估随机森林模型"""
    # 创建随机森林分类器
    rf = RandomForestClassifier(n_estimators=n_trees,
                              max_samples=max_samples,
                              max_features=max_features,
                              n_jobs=-1,
                              random_state=np.random.randint(0, 10000))
    
    # 训练模型
    rf.fit(X_train, y_train)
    
    # 在验证集上预测
    y_pred = rf.predict(X_val)
    
    # 计算总体精度和混淆矩阵
    acc = accuracy_score(y_val, y_pred)
    cm = confusion_matrix(y_val, y_pred)
    
    return acc, cm

def main():
    # 输入输出路径
    image_path = r'E:\03正交变(实验中)\01WV3_8SBs\124'
    train_sample_path = r'E:\03正交变(实验中)\01WV3_8SBs\WV3_TS.img'
    mask_path = r'E:\03正交变(实验中)\01WV3_8SBs\WV3_mask'
    val_sample_path = r'E:\03正交变(实验中)\01WV3_8SBs\WV3_VS'
    output_folder = r'E:\03正交变(实验中)\01WV3_8SBs'
    
    os.makedirs(output_folder, exist_ok=True)
    
    # 加载数据
    print("开始加载影像数据...")
    image_data, image_ds = load_image(image_path)
    
    print("加载样本数据...")
    train_samples, mask, val_samples = load_samples(train_sample_path, mask_path, val_sample_path)
    
    # 准备训练数据 (使用所有训练样本)
    print("准备训练数据...")
    X_train, y_train = prepare_data(image_data, train_samples, mask)
    
    # 准备验证数据 (使用验证样本)
    print("准备验证数据...")
    X_val, y_val = prepare_data(image_data, val_samples, mask)
    
    # 释放不再需要的内存
    del image_data, train_samples, mask, val_samples
    gc.collect()
    
    # 进行10次重复运算
    n_repeats = 20
    acc_scores = []
    cms = []
    
    print(f"开始进行{n_repeats}次重复运算...")
    for i in tqdm(range(n_repeats), desc="重复运算"):
        acc, cm = evaluate_rf(X_train, y_train, X_val, y_val)
        acc_scores.append(acc)
        cms.append(cm)
    
    # 计算总体精度的均值和标准差
    mean_acc = np.mean(acc_scores)
    std_acc = np.std(acc_scores)
    
    # 输出结果
    print(f"\n10次重复运算结果:")
    print(f"总体精度均值: {mean_acc:.4f}")
    print(f"总体精度标准差: {std_acc:.4f}")
    
    # 保存结果到文件
    results_file = os.path.join(output_folder, 'rf_repeat_results.txt')
    with open(results_file, 'w') as f:
        f.write(f"重复次数: {n_repeats}\n")
        f.write(f"总体精度均值: {mean_acc:.4f}\n")
        f.write(f"总体精度标准差: {std_acc:.4f}\n\n")
        
        f.write("每次运行的精度:\n")
        for i, acc in enumerate(acc_scores):
            f.write(f"运行 {i+1}: {acc:.4f}\n")
        
        f.write("\n混淆矩阵 (最后一次运行):\n")
        np.savetxt(f, cms[-1], fmt='%d')
    
    print(f"结果已保存到: {results_file}")

if __name__ == '__main__':
    main()
