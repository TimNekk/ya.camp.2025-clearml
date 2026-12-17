import requests
import streamlit as st

API_URL = "http://127.0.0.1:8090/serve/production"

st.set_page_config(
    page_title="Amazon Reviews",
    page_icon="📦",
    layout="centered",
)

st.title("Amazon Reviews")
st.caption("Sentiment analysis · TF-IDF + BernoulliNB")

review = st.text_area(
    "Введите отзыв на английском языке",
    height=180,
    placeholder="This product is absolutely amazing!",
)

if st.button("Определить тональность", type="primary"):
    if not review.strip():
        st.warning("Введите текст отзыва")
    else:
        try:
            with st.spinner("Анализируем отзыв..."):
                response = requests.post(
                    API_URL,
                    json={"text": review},
                    timeout=60,
                )
                response.raise_for_status()
                result = response.json()

            if result["sentiment"] == "positive":
                st.success("😊 Положительный отзыв")
            else:
                st.error("😞 Отрицательный отзыв")

            with st.expander("Ответ API"):
                st.json(result)

        except requests.RequestException as error:
            st.error(f"Ошибка обращения к API: {error}")