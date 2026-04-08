import os
import numpy as np
import pandas as pd
from osgeo import gdal
import xgboost as xgb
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
    y = samples[valid_pixels]-1
    return X, y

def evaluate_xgb(X_train, y_train, X_val, y_val, n_estimators=100, learning_rate=0.1, max_depth=6):
    """评估XGBoost模型"""
    # 创建XGBoost分类器
    xgb_classifier = xgb.XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=np.random.randint(0, 10000),
        n_jobs=-1,
        use_label_encoder=False,
        eval_metric='mlogloss'
    )
    
    # 训练模型
    xgb_classifier.fit(X_train, y_train)
    
    # 在验证集上预测
    y_pred = xgb_classifier.predict(X_val)
    
    # 计算总体精度和混淆矩阵
    acc = accuracy_score(y_val, y_pred)
    cm = confusion_matrix(y_val, y_pred)
    
    return acc, cm

def main():
    # 输入输出路径
    image_path = r'E:\03正交变(实验中)\01WV3_8SBs\WV3_8SBs+4filter'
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
    
    print(f"开始进行{n_repeats}次XGBoost重复运算...")
    for i in tqdm(range(n_repeats), desc="XGBoost重复运算"):
        acc, cm = evaluate_xgb(X_train, y_train, X_val, y_val)
        acc_scores.append(acc)
        cms.append(cm)
    
    # 计算总体精度的均值和标准差
    mean_acc = np.mean(acc_scores)
    std_acc = np.std(acc_scores)
    
    # 输出结果
    print(f"\nXGBoost {n_repeats}次重复运算结果:")
    print(f"总体精度均值: {mean_acc:.4f}")
    print(f"总体精度标准差: {std_acc:.4f}")
    print(f"精度范围: {min(acc_scores):.4f} - {max(acc_scores):.4f}")
    
    # 保存结果到文件
    results_file = os.path.join(output_folder, 'xgb_repeat_results.txt')
    with open(results_file, 'w') as f:
        f.write(f"XGBoost分类器重复次数: {n_repeats}\n")
        f.write(f"总体精度均值: {mean_acc:.4f}\n")
        f.write(f"总体精度标准差: {std_acc:.4f}\n")
        f.write(f"精度范围: {min(acc_scores):.4f} - {max(acc_scores):.4f}\n\n")
        
        f.write("每次运行的精度:\n")
        for i, acc in enumerate(acc_scores):
            f.write(f"运行 {i+1}: {acc:.4f}\n")
        
        f.write("\n混淆矩阵 (最后一次运行):\n")
        np.savetxt(f, cms[-1], fmt='%d')
        
        f.write("\n模型参数:\n")
        f.write(f"n_estimators: 100\n")
        f.write(f"learning_rate: 0.1\n")
        f.write(f"max_depth: 6\n")
        f.write(f"subsample: 0.8\n")
        f.write(f"colsample_bytree: 0.8\n")
    
    # 保存详细结果到CSV文件
    csv_file = os.path.join(output_folder, 'xgb_detailed_results.csv')
    results_df = pd.DataFrame({
        'Run': range(1, n_repeats + 1),
        'Accuracy': acc_scores
    })
    results_df.to_csv(csv_file, index=False)
    
    print(f"结果已保存到: {results_file} 和 {csv_file}")

if __name__ == '__main__':
    main()
