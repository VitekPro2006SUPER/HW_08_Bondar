import streamlit as st
from PIL import Image
import pandas as pd
from model import load_model, predict, MODEL_NAME

st.set_page_config(
    page_title=f"{MODEL_NAME} Image Classifier",
    page_icon="🖼️",
    layout="centered",
)

# Ініціалізація стану сесії (лічильник та історія)
if "count" not in st.session_state:
    st.session_state.count = 0
if "history" not in st.session_state:
    st.session_state.history = []


@st.cache_resource
def get_model():
    return load_model()


# Бічна панель з налаштуваннями (покращення UI)
with st.sidebar:
    st.header("Налаштування")
    st.info(f"**Модель:** `{MODEL_NAME}` (ImageNet, 1000 класів)")
    top_k = st.slider("Кількість топ-класів (top-k)", min_value=1, max_value=10, value=5)
    threshold = st.slider(
        "Поріг упевненості (%)",
        min_value=0,
        max_value=100,
        value=10,
        help="Класи з нижчою ймовірністю будуть позначені як непевні.",
    )
    st.divider()
    st.metric("Розпізнано зображень у сесії", st.session_state.count)
    if st.button("Очистити історію"):
        st.session_state.history = []
        st.session_state.count = 0
        st.rerun()

# Основний інтерфейс
st.title(f"{MODEL_NAME} — Класифікація зображень")
st.write(
    f"Завантажте зображення (JPG/PNG), щоб класифікувати його за допомогою попередньо навченої моделі **{MODEL_NAME}** з Keras Applications."
)

with st.spinner(f"Завантаження моделі {MODEL_NAME}..."):
    model = get_model()

uploaded_file = st.file_uploader("Завантажте JPG/PNG", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Завантажене зображення", use_container_width=True)

        if st.button("Розпізнати", type="primary"):
            with st.spinner("Виконується класифікація..."):
                preds = predict(model, image, top=top_k)

            st.session_state.count += 1
            best_label = preds[0][1].replace("_", " ").title()
            best_prob = float(preds[0][2]) * 100
            st.session_state.history.insert(
                0,
                {
                    "Файл": uploaded_file.name,
                    "Найкращий клас": best_label,
                    "Ймовірність (%)": round(best_prob, 2),
                },
            )

            st.subheader("Результати класифікації:")

            if best_prob < threshold:
                st.warning(
                    f"Увага! Найвища ймовірність ({best_prob:.2f}%) нижча за встановлений поріг ({threshold}%)."
                )

            chart_data = []
            for _, label, prob in preds:
                prob_pct = float(prob) * 100
                clean_label = label.replace("_", " ").title()
                chart_data.append({"Клас": clean_label, "Ймовірність (%)": prob_pct})

                col1, col2 = st.columns([3, 1])
                with col1:
                    badge = "✅" if prob_pct >= threshold else "⚠️"
                    st.write(f"{badge} **{clean_label}**")
                    st.progress(float(prob))
                with col2:
                    st.write(f"**{prob_pct:.2f}%**")

            st.subheader("Діаграма ймовірностей")
            df = pd.DataFrame(chart_data).set_index("Клас")
            st.bar_chart(df)

    except Exception as e:
        st.error(f"Не вдалося обробити файл. Переконайтеся, що це коректне зображення. Деталі: {e}")

# Історія розпізнавань
if st.session_state.history:
    with st.expander("Історія розпізнавань у цій сесії"):
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True)