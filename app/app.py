
import streamlit as st
import os
import joblib
import pandas as pd
import json

from dotenv import load_dotenv
from langfuse import get_client, observe
from langfuse.openai import OpenAI


# Konfiguracja aplikacji
st.set_page_config(
    page_title="Half Marathon Prediction",
    page_icon="🏃",
    layout="centered"
)

# Wczytanie zmiennych środowiskowych
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(project_root, ".env"))

# Wczytanie wytrenowanego modelu ML
model_path = os.path.join(
    project_root,
    "models",
    "linear_regression_model.pkl"
)

model = joblib.load(model_path)

# Inicjalizacja Langfuse
langfuse_client = get_client()

# Interfejs aplikacji
st.title("🏃 Half Marathon Prediction")

st.write(
    "Aplikacja do eksperymentalnego szacowania czasu ukończenia półmaratonu."
)

st.info(
    "Model jest prototypem badawczym. Jego obecne dane wejściowe "
    "nie odpowiadają jeszcze testowi 5 km wykonanemu przed przygotowaniami."
)

# Wyodrębnianie danych biegacza za pomocą OpenAI
@observe(
    name="extract-runner-data",
    capture_input=False,
    capture_output=False
)

def extract_runner_data(user_text, api_key):

    user_openai_client = OpenAI(api_key=api_key)

    response = user_openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """
                Wyodrębnij z tekstu użytkownika trzy informacje:
                - płeć: Kobieta lub Mężczyzna
                - wiek: liczba całkowita
                - czas_5km: czas w formacie MM:SS

                Zwróć wyłącznie poprawny JSON w formacie:
                {
                    "plec": null,
                    "wiek": null,
                    "czas_5km": null
                }

                Jeśli informacji brakuje lub jest niejednoznaczna,
                pozostaw odpowiednią wartość jako null.
                Nie zgaduj brakujących danych.
                """
            },
            {
                "role": "user",
                "content": user_text
            }
        ],
        response_format={"type": "json_object"},
        max_tokens=150
    )

    runner_data = json.loads(response.choices[0].message.content)

    is_complete = all(
        runner_data.get(field) is not None
        for field in ["plec", "wiek", "czas_5km"]
    )

    langfuse_client.score_current_trace(
        name="runner_data_completeness",
        value=1 if is_complete else 0,
        data_type="BOOLEAN",
        comment=(
            "All required fields extracted"
            if is_complete
            else "At least one required field is missing"
        )
    )

    return runner_data


# Asystent AI - panel boczny

def logout():
    st.session_state.pop("openai_key", None)
    st.session_state.pop("runner_data", None)
    old_description_version = st.session_state.get("description_version", 0)

    st.session_state.pop(
        f"runner_description_{old_description_version}",
        None
    )

    st.session_state["description_version"] = old_description_version + 1
    st.session_state["form_version"] = (
    st.session_state.get("form_version", 0) + 1
)

    old_key = st.session_state.get("key_input_version", 0)
    st.session_state.pop(f"openai_key_input_{old_key}", None)

    st.session_state["key_input_version"] = old_key + 1


with st.sidebar:
    st.header("Asystent AI")
    st.caption("Korzystaj z własnego klucza OpenAI.")

    key_version = st.session_state.get("key_input_version", 0)

    user_api_key = st.text_input(
        "Twój klucz OpenAI API",
        type="password",
        placeholder="Wklej swój klucz API",
        key=f"openai_key_input_{key_version}"
    )

    if st.button("Zatwierdź klucz OpenAI", use_container_width=True):
        if user_api_key.strip():
            st.session_state["openai_key"] = user_api_key.strip()
            st.success("Klucz został wprowadzony.")
        else:
            st.warning("Najpierw wklej swój klucz API.")

    st.button(
        "Wyloguj",
        use_container_width=True,
        on_click=logout
    )

# Wprowadzanie danych za pomocą opisu tekstowego
st.header("Opowiedz nam o sobie")

description_version = st.session_state.get("description_version", 0)

runner_description = st.text_area(
    "Przedstaw się i opowiedz o swoim wyniku na 5 km",
    placeholder=(
        "Np. Jestem kobietą, mam 30 lat "
        "i przebiegłam 5 km w 28 minut i 45 sekund."
    ),
    key=f"runner_description_{description_version}"
)

extract_button = st.button("Odczytaj moje dane za pomocą AI")

if extract_button:
    if not user_api_key:
        st.warning("Wprowadź swój klucz OpenAI API w panelu bocznym.")
    elif not runner_description.strip():
        st.warning("Wpisz kilka informacji o sobie.")
    else:
        try:
            with st.spinner("AI analizuje podane informacje..."):
                runner_data = extract_runner_data(
                    runner_description,
                    user_api_key
                )

            st.session_state["runner_data"] = runner_data

            form_version = st.session_state.get("form_version", 0)

            if runner_data.get("plec") in ["Kobieta", "Mężczyzna"]:
                st.session_state[f"gender_input_{form_version}"] = runner_data["plec"]

            if isinstance(runner_data.get("wiek"), int):
                if 15 <= runner_data["wiek"] <= 100:
                    st.session_state[f"age_input_{form_version}"] = runner_data["wiek"]

            if runner_data.get("czas_5km"):
                st.session_state[f"five_k_time_input_{form_version}"] = runner_data["czas_5km"]

            missing_fields = [
                field
                for field in ["plec", "wiek", "czas_5km"]
                if runner_data.get(field) is None
            ]

            if missing_fields:
                field_names = {
                    "plec": "płeć",
                    "wiek": "wiek",
                    "czas_5km": "czas na 5 km"
                }

                missing_text = ", ".join(
                    field_names[field] for field in missing_fields
                )

                st.warning(
                    f"Brakuje następujących informacji: {missing_text}."
                )
            else:
                st.success("AI rozpoznało wszystkie potrzebne dane!")

            st.write("Rozpoznane informacje:")
            st.write(f"**Płeć:** {runner_data.get('plec') or 'Brak danych'}")
            st.write(f"**Wiek:** {runner_data.get('wiek') or 'Brak danych'}")
            st.write(f"**Czas na 5 km:** {runner_data.get('czas_5km') or 'Brak danych'}")

        except Exception:
            st.error(
                "Nie udało się odczytać danych. "
                "Sprawdź klucz API i spróbuj ponownie."
            )

# Dane rozpoznane przez AI - wartości początkowe formularza
runner_data = st.session_state.get("runner_data", {})

gender_options = ["Wybierz płeć", "Kobieta", "Mężczyzna"]

default_gender = runner_data.get("plec")
gender_index = (
    gender_options.index(default_gender)
    if default_gender in gender_options
    else 0
)

default_age = runner_data.get("wiek")

if not isinstance(default_age, int) or not 15 <= default_age <= 100:
    default_age = None

default_five_k_time = runner_data.get("czas_5km") or ""

# Formularz prognozy czasu półmaratonu
st.header("Sprawdź rozpoznane dane")
st.caption(
    "Sprawdź dane rozpoznane przez AI. Możesz je poprawić "
    "przed obliczeniem prognozy. "
    "Uwaga: model ma charakter eksperymentalny. "
    "Dane treningowe obejmują międzyczas 5 km z półmaratonu, "
    "a nie test wykonany przed przygotowaniami."
)
form_version = st.session_state.get("form_version", 0)

with st.form(f"prediction_form_{form_version}"):
    gender = st.selectbox(
        "Płeć",
        options=gender_options,
        index=gender_index,
        key=f"gender_input_{form_version}"
    )

    age = st.number_input(
        "Wiek",
        min_value=15,
        max_value=100,
        value=default_age,
        key=f"age_input_{form_version}",
        placeholder="Wpisz swój wiek"
    )

    five_k_time = st.text_input(
        "Czas testu na 5 km (MM:SS)",
        value=default_five_k_time,
        key=f"five_k_time_input_{form_version}",
        placeholder="np. 25:30"
    )

    submitted = st.form_submit_button("Przewidź czas półmaratonu")

    if submitted:
        try:
            minutes, seconds = map(int, five_k_time.split(":"))

            if minutes < 0 or seconds < 0 or seconds >= 60:
                raise ValueError

            five_k_seconds = minutes * 60 + seconds

            if five_k_seconds < 12 * 60 or five_k_seconds > 60 * 60:
                raise ValueError("Czas musi mieścić się w zakresie 12:00–60:00.")

            gender_num = 0 if gender == "Kobieta" else 1

            input_data = pd.DataFrame([{
                "Płeć_num": gender_num,
                "Wiek": age,
                "5 km Czas sekundy": five_k_seconds
            }])

            prediction = model.predict(input_data)[0]

            prediction_minutes = int(prediction // 60)
            prediction_seconds = int(prediction % 60)
            prediction_total_minutes = prediction / 60
            predicted_pace_seconds = prediction / 21.0975
            pace_minutes = int(predicted_pace_seconds // 60)
            pace_seconds = int(predicted_pace_seconds % 60)

            st.subheader("Twój przewidywany wynik")

            st.metric(
                label="Przewidywany czas półmaratonu",
                value=(
                    f"{prediction_minutes // 60:02d}:"
                    f"{prediction_minutes % 60:02d}:"
                    f"{prediction_seconds:02d}"
                )
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    label="Czas w minutach",
                    value=f"{prediction_total_minutes:.1f} min"
                )

            with col2:
                st.metric(
                    label="Średnie tempo",
                    value=f"{pace_minutes}:{pace_seconds:02d} min/km"
                )

        except ValueError as e:
            if str(e):
                st.error(str(e))
            else:
                st.error(
                    "Podaj prawidłowy czas 5 km w formacie MM:SS, "
                    "np. 25:30. Sekundy muszą być mniejsze niż 60."
                )