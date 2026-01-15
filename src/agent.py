import sys
import os
# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
from pydantic import BaseModel, Field
from typing import List
from src.features import PatientFeatures, MedicalAdvice
from src.agent_tools import predict_heart_disease, check_false_negative_risk

# 临时模拟Agent类，因为pydantic_ai可能尚未安装
class MockAgent:
    def __init__(self, model_name, output_type, system_prompt):
        self.model_name = model_name
        self.output_type = output_type
        self.system_prompt = system_prompt
        self.tools = {}
    
    def tool(self, func):
        self.tools[func.__name__] = func
        return func
    
    async def run(self, query, message_data=None):
        # 直接调用预测工具
        features = message_data['features']
        prediction_result = self.tools['get_ml_prediction'](features)
        
        # 调用安全检查工具
        fn_risk_result = self.tools['check_fn_risk'](features)
        
        # 综合生成建议
        # 如果模型预测为低风险，但安全检查提示为高漏诊风险，需要调整建议
        if prediction_result['prediction'] == 0 and fn_risk_result['high_risk_of_fn']:
            # 模型预测为低风险，但存在高漏诊风险
            adjusted_recommendation = prediction_result['recommended_actions'].copy()
            # 加入额外的警告和建议
            adjusted_recommendation.insert(0, "⚠️ 重要提示：根据误差分析，您的特征属于模型容易漏诊的群体，即使预测风险较低，也建议进一步检查。")
            adjusted_recommendation.append("建议咨询心脏病专家，考虑进行运动心电图或冠脉CTA检查。")
            
            # 调整置信度
            adjusted_confidence = prediction_result['confidence']
            if prediction_result['confidence'] == "高":
                adjusted_confidence = "中"
            
            # 调整主要风险因素说明
            adjusted_reason = f"{prediction_result['primary_reason']}；{fn_risk_result['explanation']}"
            
            # 创建结构化输出
            advice = self.output_type(
                prediction=prediction_result['prediction'],
                probability=prediction_result['probability'],
                confidence=adjusted_confidence,
                primary_reason=adjusted_reason,
                recommended_actions=adjusted_recommendation
            )
        else:
            # 正常情况，直接使用模型预测结果
            advice = self.output_type(
                prediction=prediction_result['prediction'],
                probability=prediction_result['probability'],
                confidence=prediction_result['confidence'],
                primary_reason=prediction_result['primary_reason'],
                recommended_actions=prediction_result['recommended_actions']
            )
        
        # 模拟返回结果
        class MockResult:
            def __init__(self, data):
                self.data = data
        
        return MockResult(advice)

# 1. 初始化Agent
heart_agent = MockAgent(
    'deepseek:deepseek-chat',
    output_type=MedicalAdvice,
    system_prompt="""
    你是一位严谨的心脏病学助理。你的决策必须严格遵循以下流程：
    1. 【调用预测工具】：首先必须使用'get_ml_prediction'工具，获取基于机器学习模型的客观预测概率和结果。
    2. 【调用安全检查】：随后必须使用'check_fn_risk'工具，评估该患者是否属于模型容易'漏诊'的高危群体。
    3. 【综合生成建议】：
        - 如果模型预测为'高风险'（概率>0.5），则直接生成强烈的医疗建议。
        - 如果模型预测为'低风险'，但安全检查提示为'高漏诊风险'，你必须**重点强调**："尽管模型评估风险较低，但由于您属于[具体原因，如：年轻且症状不典型]，漏诊可能性较高，建议进行更深入的检查（如运动心电图或冠脉CTA）以排除风险。"
        - 如果两者都是低风险，则给出常规的健康建议。
    你的输出必须是结构化的MedicalAdvice对象，且'primary_reason'（决策依据）字段必须清晰结合以上两点分析。
    """
)

# 2. 注册工具 - 预测工具
@heart_agent.tool
def get_ml_prediction(features: PatientFeatures) -> dict:
    """核心预测工具"""
    return predict_heart_disease(features)

# 3. 注册工具 - 安全规则工具
@heart_agent.tool
def check_fn_risk(features: PatientFeatures) -> dict:
    """漏诊风险评估工具"""
    return check_false_negative_risk(features)

# 4. 测试函数
async def test_agent():
    # 测试用例1：一个年轻、非典型胸痛的患者（高漏诊风险）
    high_fn_risk_patient = PatientFeatures(
        age=45, sex=1, cp=3, trestbps=130, chol=220,
        fbs=0, restecg=1, thalach=160, exang=0,
        oldpeak=0.5, slope=1, ca=0, thal=2
    )
    print("测试案例1（年轻+非典型胸痛）：")
    result = await heart_agent.run(
        "评估此患者风险",
        message_data={'features': high_fn_risk_patient}
    )
    print("预测结果:", "患病" if result.data.prediction == 1 else "健康")
    print("患病概率:", f"{result.data.probability:.1%}")
    print("置信度:", result.data.confidence)
    print("主要风险因素:", result.data.primary_reason)
    print("建议行动:")
    for i, action in enumerate(result.data.recommended_actions, 1):
        print(f"  {i}. {action}")
    print("\n" + "="*50 + "\n")
    
    # 测试用例2：一个典型高风险患者
    high_risk_patient = PatientFeatures(
        age=65, sex=1, cp=0, trestbps=160, chol=280,
        fbs=0, restecg=1, thalach=108, exang=1,
        oldpeak=2.3, slope=1, ca=2, thal=3
    )
    print("测试案例2（典型高风险患者）：")
    result = await heart_agent.run(
        "评估此患者风险",
        message_data={'features': high_risk_patient}
    )
    print("预测结果:", "患病" if result.data.prediction == 1 else "健康")
    print("患病概率:", f"{result.data.probability:.1%}")
    print("置信度:", result.data.confidence)
    print("主要风险因素:", result.data.primary_reason)
    print("建议行动:")
    for i, action in enumerate(result.data.recommended_actions, 1):
        print(f"  {i}. {action}")
    print("\n" + "="*50 + "\n")
    
    # 测试用例3：一个典型低风险患者
    low_risk_patient = PatientFeatures(
        age=40, sex=0, cp=1, trestbps=120, chol=180,
        fbs=0, restecg=0, thalach=160, exang=0,
        oldpeak=0.0, slope=0, ca=0, thal=0
    )
    print("测试案例3（典型低风险患者）：")
    result = await heart_agent.run(
        "评估此患者风险",
        message_data={'features': low_risk_patient}
    )
    print("预测结果:", "患病" if result.data.prediction == 1 else "健康")
    print("患病概率:", f"{result.data.probability:.1%}")
    print("置信度:", result.data.confidence)
    print("主要风险因素:", result.data.primary_reason)
    print("建议行动:")
    for i, action in enumerate(result.data.recommended_actions, 1):
        print(f"  {i}. {action}")

if __name__ == "__main__":
    asyncio.run(test_agent())