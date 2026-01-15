from pydantic import BaseModel, Field
from typing import List

# Agent的输入：必须与heart.csv的特征列完全对应
class PatientFeatures(BaseModel):
    age: int = Field(..., ge=0, le=120, description="年龄")
    sex: int = Field(..., ge=0, le=1, description="性别 (1=男; 0=女)")
    cp: int = Field(..., ge=0, le=3, description="胸痛类型 (0=典型心绞痛; 1=非典型心绞痛; 2=非心绞痛性胸痛; 3=无症状)")
    trestbps: int = Field(..., description="静息血压")
    chol: int = Field(..., description="血清胆固醇")
    fbs: int = Field(..., ge=0, le=1, description="空腹血糖 > 120 mg/dl (1=是; 0=否)")
    restecg: int = Field(..., ge=0, le=2, description="静息心电图结果 (0=正常; 1=ST段异常; 2=左心室肥大)")
    thalach: int = Field(..., description="最大心率")
    exang: int = Field(..., ge=0, le=1, description="运动诱发心绞痛 (1=是; 0=否)")
    oldpeak: float = Field(..., description="运动诱导的ST段压低")
    slope: int = Field(..., ge=0, le=2, description="ST段峰斜率 (0=上升; 1=平坦; 2=下降)")
    ca: int = Field(..., ge=0, le=4, description="主要血管数量")
    thal: int = Field(..., ge=0, le=3, description="地中海贫血 (0=正常; 1=固定缺陷; 2=可逆缺陷; 3=未知)")

# Agent的结构化输出
class MedicalAdvice(BaseModel):
    prediction: int = Field(..., description="模型预测 (0=健康，1=患病)")
    probability: float = Field(..., ge=0, le=1, description="患病概率")
    confidence: str = Field(..., description="置信度水平 (高/中/低)")
    primary_reason: str = Field(..., description="主要风险因素解释")
    recommended_actions: List[str] = Field(..., min_items=1, description="建议行动清单")