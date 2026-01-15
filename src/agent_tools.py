import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from .features import PatientFeatures

# 加载模型
MODEL_PATH = Path(__file__).parent.parent / "models" / "best_lgb_model.pkl"
model = joblib.load(MODEL_PATH)

def predict_heart_disease(patient_features: PatientFeatures) -> dict:
    """核心ML工具：调用模型进行预测。"""
    # 特征映射：将数值特征转换为模型训练时的原始字符串值
    sex_map = {0: 'F', 1: 'M'}
    cp_map = {0: 'TA', 1: 'ATA', 2: 'NAP', 3: 'ASY'}
    restecg_map = {0: 'Normal', 1: 'ST', 2: 'LVH'}
    exang_map = {0: 'N', 1: 'Y'}
    slope_map = {0: 'Up', 1: 'Flat', 2: 'Down'}
    
    # 将PatientFeatures转换为模型可接受的DataFrame格式
    # 注意：列名必须与训练时一致
    patient_data = pd.DataFrame({
        'Age': [patient_features.age],
        'Sex': [sex_map[patient_features.sex]],
        'ChestPainType': [cp_map[patient_features.cp]],
        'RestingBP': [patient_features.trestbps],
        'Cholesterol': [patient_features.chol],
        'FastingBS': [patient_features.fbs],
        'RestingECG': [restecg_map[patient_features.restecg]],
        'MaxHR': [patient_features.thalach],
        'ExerciseAngina': [exang_map[patient_features.exang]],
        'Oldpeak': [patient_features.oldpeak],
        'ST_Slope': [slope_map[patient_features.slope]]
    })
    
    # 进行预测
    probability = model.predict_proba(patient_data)[0, 1]
    prediction = int(probability > 0.5)
    
    # 确定置信度
    if probability > 0.8 or probability < 0.2:
        confidence = "高"
    elif probability > 0.6 or probability < 0.4:
        confidence = "中"
    else:
        confidence = "低"
    
    # 确定主要风险因素（简化版本）
    primary_reason = ""
    if patient_features.cp == 3:  # ASY - 非典型胸痛
        primary_reason = "非典型胸痛是主要风险因素"
    elif patient_features.exang == 1:  # 运动诱发心绞痛
        primary_reason = "运动诱发心绞痛是主要风险因素"
    elif patient_features.slope == 1 or patient_features.slope == 2:  # ST段平坦或下降
        primary_reason = "ST段异常是主要风险因素"
    elif patient_features.oldpeak > 1.0:  # ST段压低程度高
        primary_reason = "ST段压低程度高是主要风险因素"
    elif patient_features.thal != 0:  # 地中海贫血异常
        primary_reason = "地中海贫血异常是主要风险因素"
    elif patient_features.ca > 1:  # 主要血管数量多
        primary_reason = "主要血管数量多是主要风险因素"
    else:
        primary_reason = "多种因素综合影响"
    
    # 生成建议行动
    recommended_actions = []
    if prediction == 1:
        recommended_actions.append("立即咨询心脏科医生")
        recommended_actions.append("考虑进一步的诊断测试，如心脏超声或冠脉造影")
        recommended_actions.append("改善生活方式：戒烟、控制血压和胆固醇")
    else:
        recommended_actions.append("保持健康的生活方式")
        recommended_actions.append("定期进行心脏健康检查")
        recommended_actions.append("继续监测血压和胆固醇水平")
    
    return {
        "prediction": prediction,
        "probability": float(probability),
        "confidence": confidence,
        "primary_reason": primary_reason,
        "recommended_actions": recommended_actions
    }

def check_false_negative_risk(patient_features: PatientFeatures) -> dict:
    """
    安全检查工具：基于误差分析，评估患者特征是否属于模型易漏诊的群体。
    返回一个风险标志和解释。
    """
    risk_flags = []
    explanation_parts = []

    # 规则1：年轻患者（根据误差分析，假阴性平均年龄约52岁）
    if patient_features.age < 55:  # 设定一个略低于均值的阈值
        risk_flags.append("YOUNG_PATIENT")
        explanation_parts.append(f"患者年龄较轻({patient_features.age}岁)，模型在年轻群体上曾有漏诊记录。")

    # 规则2：胸痛类型为非典型（ASY）
    # 根据数据分析，ASY占假阴性样本的52.9%，对应数值编码为3
    if patient_features.cp == 3:
        risk_flags.append("ATYPICAL_PAIN")
        explanation_parts.append("胸痛类型为‘非典型心绞痛’，这是模型判断的模糊地带。")

    # 规则3：ST段压低程度轻（Oldpeak值小）
    if patient_features.oldpeak < 1.0:  # 设定一个阈值
        risk_flags.append("MILD_ST_DEPRESSION")
        explanation_parts.append(f"ST段压低程度较轻(Oldpeak={patient_features.oldpeak})，典型风险信号较弱。")

    # 规则4：运动诱发心绞痛为否（N）
    if patient_features.exang == 0:  # 0表示无运动诱发心绞痛
        risk_flags.append("NO_EXERCISE_ANGINA")
        explanation_parts.append("无运动诱发心绞痛，典型风险信号不明显。")

    # 综合判断
    high_risk = len(risk_flags) >= 2  # 如果触发两条及以上规则，则视为高漏诊风险

    return {
        "high_risk_of_fn": high_risk,
        "triggered_flags": risk_flags,
        "explanation": "; ".join(explanation_parts) if explanation_parts else "患者特征不属于已知的高漏诊风险模式。"
    }