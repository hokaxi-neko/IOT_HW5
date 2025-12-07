import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np
import pandas as pd

# ----------------------------
# 載入模型（使用 cache 避免重複下載）
# ----------------------------
@st.cache_resource
def load_model():
    model_name = "roberta-base-openai-detector"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    return tokenizer, model

tokenizer, model = load_model()

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("🧠 AI vs Human 文章偵測器 (AI Detector)")
st.write("輸入任意一段文字，系統會判斷它較像 AI 生成還是人類撰寫。")

text = st.text_area("請輸入文本...", height=200)

if st.button("分析"):
    if len(text.strip()) == 0:
        st.warning("請輸入文本後再分析。")
    else:
        # ----------------------------
        # 模型推論
        # ----------------------------
        inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)

        with torch.no_grad():
            outputs = model(**inputs)

        # logits → softmax 機率
        logits = outputs.logits.detach().numpy()[0]
        probs = np.exp(logits) / np.sum(np.exp(logits))

        human_prob = round(float(probs[0]) * 100, 2)
        ai_prob = round(float(probs[1]) * 100, 2)

        # ----------------------------
        # 顯示結果
        # ----------------------------
        st.subheader("📌 判斷結果")
        st.metric("AI 生成機率", f"{ai_prob}%")
        st.metric("Human 生成機率", f"{human_prob}%")

        # ----------------------------
        # 視覺化圖表
        # ----------------------------
        st.subheader("📊 機率圖")

        df = pd.DataFrame({
            "label": ["AI", "Human"],
            "probability": [ai_prob, human_prob]
        })

        st.bar_chart(df.set_index("label"))

        # ----------------------------
        # 解讀
        # ----------------------------
        if ai_prob > 60:
            st.info("🧠 這段文字 **很可能是 AI 生成**。")
        else:
            st.success("👤 這段文字 **較可能是人類撰寫**。")
