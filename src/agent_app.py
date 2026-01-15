import sys
import os
# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pydantic import BaseModel, Field
from typing import List
from src.features import PatientFeatures, MedicalAdvice
from src.agent_tools import predict_heart_disease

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
        # 直接调用预测工具，模拟Agent的行为
        features = message_data['features']
        result = self.tools['get_ml_prediction'](features)
        
        # 创建结构化输出
        advice = self.output_type(
            prediction=result['prediction'],
            probability=result['probability'],
            confidence=result['confidence'],
            primary_reason=result['primary_reason'],
            recommended_actions=result['recommended_actions']
        )
        
        # 模拟返回结果
        class MockResult:
            def __init__(self, data):
                self.data = data
        
        return MockResult(advice)

# 1. 创建Agent，指定DeepSeek模型和结构化输出
heart_agent = MockAgent(
    'deepseek:deepseek-chat',
    # 导入你定义的结构化输出模型
    output_type=MedicalAdvice,
    # 系统提示词，指导Agent的行为逻辑
    system_prompt=(
        "你是一名专业的心脏病风险评估助手。请遵循以下步骤：\n"
        "1. 严格依据用户提供的患者特征，调用预测工具获取风险概率。\n"
        "2. 根据预测概率（阈值0.5）判断患病风险等级（高/中/低）。\n"
        "3. 结合医学常识（重点参考胸痛类型、ST段压低、最大心率等关键指标），用简洁的语言解释主要风险因素。\n"
        "4. 生成具体、可执行的建议清单（如“建议进行运动心电图检查”、“控制胆固醇饮食”）。\n"
        "5. 特别注意：对于高风险预测，务必给出严肃的医疗建议（如“立即就医”）。"
    ),
)

# 2. 将预测工具注册给Agent
@heart_agent.tool
def get_ml_prediction(features: PatientFeatures) -> dict:
    """核心工具：调用机器学习模型。"""
    return predict_heart_disease(features)

# 3. 主函数：运行一个测试
async def main():
    # 创建一个测试患者（使用数值！）
    test_patient = PatientFeatures(
        age=65, sex=1, cp=2, trestbps=160,
        chol=280, fbs=0, restecg=1, thalach=108,
        exang=1, oldpeak=2.3, slope=1, ca=2, thal=3
    )
    print("测试患者特征：", test_patient.dict())
    
    # 运行Agent
    result = await heart_agent.run(
        f"请评估这位患者的冠心病风险。",
        message_data={'features': test_patient}
    )
    # 输出结构化的建议
    print("\n=== 智能评估报告 ===")
    print(f"预测结果: {'患病' if result.data.prediction == 1 else '健康'}")
    print(f"患病概率: {result.data.probability:.1%}")
    print(f"置信度: {result.data.confidence}")
    print(f"主要风险因素: {result.data.primary_reason}")
    print("建议行动:")
    for i, action in enumerate(result.data.recommended_actions, 1):
        print(f"  {i}. {action}")

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())