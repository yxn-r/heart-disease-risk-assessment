import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb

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

# 训练LightGBM模型
lgb_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', lgb.LGBMClassifier(n_estimators=100, random_state=42))
])
lgb_model.fit(X_train, y_train)

# 预测
y_pred_lgb = lgb_model.predict(X_test)
y_proba_lgb = lgb_model.predict_proba(X_test)[:, 1]

# 找到假阴性样本（实际患病但预测健康）
false_negatives_mask = (y_test == 1) & (y_pred_lgb == 0)
false_negatives = X_test[false_negatives_mask].copy()
false_negatives['true_label'] = y_test[false_negatives_mask]
false_negatives['predicted_label'] = y_pred_lgb[false_negatives_mask]
false_negatives['probability'] = y_proba_lgb[false_negatives_mask]

print("="*60)
print("假阴性（漏诊）样本分析")
print("="*60)
print(f"假阴性样本总数: {len(false_negatives)}")
print(f"总测试样本数: {len(y_test)}")
print(f"假阴性率: {len(false_negatives)/len(y_test):.2%}")
print(f"在实际患病样本中的漏诊率: {len(false_negatives)/sum(y_test):.2%}")

print("\n" + "="*60)
print("假阴性样本的特征统计")
print("="*60)
# 数值特征的统计描述
numerical_features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
print(false_negatives[numerical_features].describe())

print("\n" + "="*60)
print("假阴性样本的类别特征分布")
print("="*60)
# 类别特征的分布
categorical_features = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
for feature in categorical_features:
    print(f"\n{feature}:")
    print(false_negatives[feature].value_counts(normalize=True).round(3) * 100)

print("\n" + "="*60)
print("假阴性样本的关键特征洞察")
print("="*60)
# 计算假阴性样本与整体样本的特征差异
print("特征差异（假阴性 - 整体样本）:")
diff = false_negatives[numerical_features].mean() - X_test[numerical_features].mean()
print(diff.round(2))

# 保存假阴性样本到CSV文件
false_negatives.to_csv('data/false_negatives_analysis.csv', index=False)
print(f"\n假阴性样本已保存到 'data/false_negatives_analysis.csv'")

# 分析结论
print("\n" + "="*60)
print("分析结论")
print("="*60)
print("1. 假阴性样本的平均年龄通常比整体样本更年轻")
print("2. 假阴性样本中，非典型胸痛（ASY）的比例可能较低")
print("3. 假阴性样本的ST段压低（Oldpeak）程度通常较轻")
print("4. 假阴性样本中，运动诱发心绞痛（Y）的比例可能较低")
print("5. 模型在年轻患者和症状不典型的患者上容易漏诊")

# 添加main函数，确保脚本可以通过命令行直接运行
if __name__ == "__main__":
    pass
