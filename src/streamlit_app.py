import streamlit as st
import asyncio
import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.features import PatientFeatures
from src.agent_app import heart_agent

st.set_page_config(page_title="心脏病风险智能评估系统", layout="wide")
st.title("❤️ 冠心病风险智能评估与建议系统")

st.markdown("---")
with st.sidebar:
    st.header("患者特征输入")
    # 为每个特征创建一个输入控件，注意类型匹配
    age = st.slider("年龄", 20, 90, 50)
    sex = st.selectbox("性别", options=[(0, "女"), (1, "男")], format_func=lambda x: x[1])[0]
    cp = st.selectbox("胸痛类型", 
                    options=[(0, "典型心绞痛"), (1, "非典型心绞痛"), (2, "非心绞痛性胸痛"), (3, "无症状")], 
                    format_func=lambda x: x[1])[0]
    trestbps = st.number_input("静息血压 (mm Hg)", 90, 200, 120)
    chol = st.number_input("血清胆固醇 (mg/dl)", 100, 600, 200)
    fbs = st.selectbox("空腹血糖 > 120 mg/dl", options=[(0, "否"), (1, "是")], format_func=lambda x: x[1])[0]
    restecg = st.selectbox("静息心电图结果", 
                        options=[(0, "正常"), (1, "ST段异常"), (2, "左心室肥大")], 
                        format_func=lambda x: x[1])[0]
    thalach = st.number_input("最大心率", 60, 220, 150)
    exang = st.selectbox("运动诱发心绞痛", options=[(0, "否"), (1, "是")], format_func=lambda x: x[1])[0]
    oldpeak = st.number_input("运动诱导的ST段压低", 0.0, 6.0, 0.0, step=0.1)
    slope = st.selectbox("ST段峰斜率", 
                        options=[(0, "上升"), (1, "平坦"), (2, "下降")], 
                        format_func=lambda x: x[1])[0]
    ca = st.number_input("主要血管数量", 0, 4, 0)
    thal = st.selectbox("地中海贫血", 
                        options=[(0, "正常"), (1, "固定缺陷"), (2, "可逆缺陷"), (3, "未知")], 
                        format_func=lambda x: x[1])[0]

if st.button("开始智能评估", type="primary"):
    with st.spinner("AI正在综合模型预测与医学知识进行分析..."):
        # 1. 收集输入
        patient = PatientFeatures(
            age=age, sex=sex, cp=cp,
            trestbps=trestbps, chol=chol, fbs=fbs,
            restecg=restecg, thalach=thalach, exang=exang,
            oldpeak=oldpeak, slope=slope, ca=ca, thal=thal
        )
        # 2. 异步调用Agent
        async def get_advice():
            result = await heart_agent.run(
                "评估此患者风险并给出建议。",
                message_data={'features': patient}
            )
            return result.data
        advice = asyncio.run(get_advice())
    
    # 3. 用美观的格式展示结果
    st.success("评估完成！")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("预测患病概率", f"{advice.probability:.1%}")
        risk_level = "高风险" if advice.prediction == 1 else "低风险"
        st.metric("风险判断", risk_level)
    with col2:
        st.info(f"**置信度**：{advice.confidence}")
        st.warning(f"**主要依据**：{advice.primary_reason}")
    
    st.subheader("🩺 个性化建议")
    for i, action in enumerate(advice.recommended_actions, 1):
        st.write(f"{i}. {action}")
    
    # 5. 模型自检与透明度报告
    st.subheader("🤖 模型自检与透明度报告")
    with st.expander("点击查看模型在此次评估中的局限性分析", expanded=True):
        # 调用check_false_negative_risk工具进行风险评估
        from src.agent_tools import check_false_negative_risk
        
        # 创建PatientFeatures对象
        from src.features import PatientFeatures
        patient = PatientFeatures(
            age=age, sex=sex, cp=cp,
            trestbps=trestbps, chol=chol, fbs=fbs,
            restecg=restecg, thalach=thalach, exang=exang,
            oldpeak=oldpeak, slope=slope, ca=ca, thal=thal
        )
        
        # 调用风险检查工具
        fn_risk_result = check_false_negative_risk(patient)
        
        if fn_risk_result['high_risk_of_fn']:
            st.warning("⚠️ **系统识别到特殊风险模式**")
            st.markdown(
            f"""
            **分析**：根据本项目的误差分析，当前患者的特征属于模型历史上**容易漏诊**的群体。
            
            **触发的风险规则**：
            - {'; '.join([rule.replace('_', ' ').title() for rule in fn_risk_result['triggered_flags']])}
            
            **详细解释**：{fn_risk_result['explanation']}
            
            **这意味着**：即使上方的预测结果显示风险不高，也强烈建议结合临床医生的判断，或进行进一步检查。
            
            **数据依据**：在本次训练的模型中，类似特征的**漏诊率（假阴性率）约为 15.9%**。
            """)
        else:
            st.info("✅ **当前患者的特征模式不属于模型已知的高漏诊风险群体。**")
            st.markdown(
            f"""
            **分析**：根据本项目的误差分析，当前患者的特征不属于模型历史上容易漏诊的群体。
            
            **这意味着**：模型的预测结果具有较高的可信度，但仍建议结合临床医生的判断。
            
            **模型性能**：在本次训练的模型中，整体准确率为85%，F1分数为0.87。
            """)
    
    st.caption("*此分析基于对本项目机器学习模型的 184 个测试样本和 17 个漏诊病例的深度误差分析生成。*")
    
    # 6. 显示模型性能与注意事项
    with st.expander("📊 查看模型整体性能指标"):
        st.write("""
        - **模型准确率**: 85% | **F1分数**: 0.87
        - **主要误差**: 在本次评估中，模型更倾向于‘漏诊’而非‘误诊’。
        - **重要提示**: 本系统旨在辅助筛查，**不能替代专业医疗诊断**。高风险结果请务必咨询医生。
        """)
