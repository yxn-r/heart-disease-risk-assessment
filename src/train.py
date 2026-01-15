import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, classification_report
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import lightgbm as lgb
import joblib

# 数据加载
data = pd.read_csv('data/heart.csv')

# 特征和目标变量分离
X = data.drop('HeartDisease', axis=1)
y = data['HeartDisease']

# 确定类别特征
categorical_features = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']

# 数据划分
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 创建预处理器（处理类别特征）
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(), categorical_features)
    ],
    remainder='passthrough'  # 保留数值特征
)

# 1. 训练并评估逻辑回归（基线）
print("训练逻辑回归（基线）...")
lr_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)
print("逻辑回归结果：")
print(f"  - F1 Score: {f1_score(y_test, y_pred_lr):.3f}")
print(f"  - ROC-AUC: {roc_auc_score(y_test, lr_model.predict_proba(X_test)[:, 1]):.3f}")
print("\n" + "="*50)
print("分类报告：")
print(classification_report(y_test, y_pred_lr))
print("="*50)

# 2. 训练并评估LightGBM（进阶模型）
print("\n训练LightGBM...")
lgb_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', lgb.LGBMClassifier(n_estimators=100, random_state=42))
])
lgb_model.fit(X_train, y_train)
y_pred_lgb = lgb_model.predict(X_test)
y_proba_lgb = lgb_model.predict_proba(X_test)[:, 1]
print("LightGBM结果：")
print(f"  - F1 Score: {f1_score(y_test, y_pred_lgb):.3f}")
print(f"  - ROC-AUC: {roc_auc_score(y_test, y_proba_lgb):.3f}")
print("\n" + "="*50)
print("分类报告：")
print(classification_report(y_test, y_pred_lgb))
print("="*50)

# 3. 保存LightGBM模型（假设它更好）
joblib.dump(lgb_model, "models/best_lgb_model.pkl")
print("\n最佳模型已保存为 'models/best_lgb_model.pkl'")

# 4. 误差分析
print("\n" + "="*60)
print("误差分析")
print("="*60)

# 计算并展示预测错误的情况
error_mask = (y_pred_lgb != y_test)
error_data = X_test[error_mask].copy()
error_data['true_label'] = y_test[error_mask]
error_data['predicted_label'] = y_pred_lgb[error_mask]

print(f"错误样本数: {len(error_data)}")
print(f"错误率: {len(error_data)/len(y_test):.2%}")

# 分析假阴性（漏诊：实际患病但预测健康）和假阳性（误诊）
false_negatives = error_data[error_data['true_label'] == 1]
false_positives = error_data[error_data['true_label'] == 0]
print(f"\n假阴性（漏诊，可能更危险）: {len(false_negatives)} 个")
print(f"假阳性（误诊）: {len(false_positives)} 个")

# 可选：查看错误样本的特征分布
print("\n错误样本的特征统计:")
print(error_data.describe())

# 添加main函数，确保脚本可以通过命令行直接运行
if __name__ == "__main__":
    pass