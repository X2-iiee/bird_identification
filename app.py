import base64
import json
import os
from io import BytesIO

import streamlit as st
from groq import Groq
from PIL import Image, UnidentifiedImageError


# ---------------- Page configuration ----------------
st.set_page_config(
    page_title="BirdLens AI | Bird Identifier",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- Styling ----------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f4f8f5 0%, #eef4f7 100%);
    }
    .main-title {
        font-size: clamp(2rem, 4vw, 3.2rem);
        font-weight: 800;
        color: #173b32;
        letter-spacing: -1.5px;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #536b63;
        font-size: 1.08rem;
        margin-bottom: 1.5rem;
    }
    .info-card {
        background: rgba(255,255,255,0.92);
        border: 1px solid #dce9e1;
        border-radius: 16px;
        padding: 18px 20px;
        min-height: 140px;
        box-shadow: 0 4px 16px rgba(28, 65, 49, 0.05);
    }
    .info-card h3 {
        color: #1e5b45;
        font-size: 1.05rem;
        margin-top: 0;
    }
    .info-card p {
        color: #344a41;
        margin-bottom: 0;
    }
    div.stButton > button[kind="primary"] {
        background: #176b4b;
        border: 0;
        border-radius: 10px;
        min-height: 3rem;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- API configuration ----------------
MODEL_NAME = "qwen/qwen3.8-27b"
MAX_IMAGE_SIZE_MB = 10


def get_api_key():
    """Read the API key from Streamlit secrets or an environment variable."""
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""

    return key or os.getenv("GROQ_API_KEY", "")


def image_to_data_url(image_bytes: bytes, mime_type: str) -> str:
    """Convert uploaded image bytes to a base64 data URL for Groq."""
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def extract_json(text: str) -> dict:
    """Parse model JSON, tolerating accidental Markdown code fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise ValueError("The AI response was not valid structured JSON.")


def identify_bird(image_bytes: bytes, mime_type: str, api_key: str) -> dict:
    """Send the image to Groq and return structured bird information."""
    client = Groq(api_key=api_key)
    image_url = image_to_data_url(image_bytes, mime_type)

    prompt = """
You are an expert ornithologist and bird identification assistant.
Analyze the provided photograph carefully.

First decide whether the image clearly contains a bird.
If it does not, set "is_bird" to false and explain briefly in "notes".
If it does, identify the most likely bird. Do not invent certainty:
if exact species identification is uncertain, state the likely identification
and explain the uncertainty in "confidence" and "notes".

Return ONLY valid JSON with exactly these keys:
{
  "is_bird": true,
  "common_name": "Common name",
  "scientific_name": "Scientific name or Unknown",
  "confidence": "High, Medium, or Low",
  "habitat": "Typical natural habitat",
  "diet": "Main foods and feeding habits",
  "characteristics": ["Visible or distinctive feature 1", "Feature 2"],
  "interesting_facts": ["Fact 1", "Fact 2"],
  "notes": "Identification caveats or other useful note"
}

Use concise, beginner-friendly language. Provide general species information,
not claims that cannot be inferred from the photograph. If location is unknown,
do not guess where the photo was taken.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url},
                    },
                ],
            }
        ],
        temperature=0.2,
        max_completion_tokens=900,
        response_format={"type": "json_object"},
    )

    answer = response.choices[0].message.content
    if not answer:
        raise ValueError("The AI returned an empty response.")
    return extract_json(answer)


# ---------------- Header ----------------
st.markdown('<div class="main-title">🐦 BirdLens AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Discover the bird in your photograph with AI-powered image recognition.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("About BirdLens")
    st.write(
        "Upload a clear bird photograph. BirdLens uses Groq's vision model "
        "to suggest an identification and explain the bird's habitat, diet, "
        "and distinguishing features."
    )
    st.divider()
    st.caption("Supported formats: JPG, JPEG, PNG")
    st.caption(f"Maximum upload size: {MAX_IMAGE_SIZE_MB} MB")
    st.caption(f"Vision model: `{MODEL_NAME}`")
    st.info(
        "AI identification is a helpful suggestion, not a definitive scientific "
        "or conservation assessment. Check important identifications with a "
        "local bird expert or field guide."
    )

# ---------------- Upload and preview ----------------
left_col, right_col = st.columns([1, 1.15], gap="large")

with left_col:
    st.subheader("1. Upload a bird photograph")
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        help="Choose a clear image where the bird is visible.",
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()

        if len(image_bytes) > MAX_IMAGE_SIZE_MB * 1024 * 1024:
            st.error(f"Image is too large. Please upload an image under {MAX_IMAGE_SIZE_MB} MB.")
            uploaded_file = None
        else:
            try:
                preview = Image.open(BytesIO(image_bytes))
                preview.verify()
                preview = Image.open(BytesIO(image_bytes)).convert("RGB")
                st.image(preview, caption="Your uploaded photograph", use_container_width=True)
                st.caption(f"Image size: {preview.width} × {preview.height} pixels")
            except (UnidentifiedImageError, OSError, ValueError):
                st.error("This file is not a valid image. Please upload a JPG or PNG photograph.")
                uploaded_file = None

    analyze_clicked = st.button(
        "🔍 Identify This Bird",
        type="primary",
        use_container_width=True,
        disabled=uploaded_file is None,
    )

with right_col:
    st.subheader("2. Identification results")
    if uploaded_file is None:
        st.markdown(
            """
            <div class="info-card">
              <h3>Ready when you are!</h3>
              <p>Upload a bird photograph on the left, then select
              <b>Identify This Bird</b>. The AI results will appear here.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if analyze_clicked and uploaded_file is not None:
        api_key = get_api_key()

        if not api_key:
            st.error(
                "Groq API key not found. Add GROQ_API_KEY to "
                ".streamlit/secrets.toml or your environment variables."
            )
        else:
            mime_type = uploaded_file.type
            if mime_type not in ("image/jpeg", "image/png"):
                st.error("Unsupported image format. Please upload a JPG or PNG file.")
            else:
                try:
                    with st.spinner("🧠 BirdLens is examining the photograph..."):
                        result = identify_bird(image_bytes, mime_type, api_key)

                    if not result.get("is_bird", False):
                        st.warning(
                            result.get(
                                "notes",
                                "A bird could not be identified in this photograph.",
                            )
                        )
                    else:
                        common_name = result.get("common_name", "Unknown bird")
                        scientific_name = result.get("scientific_name", "Unknown")

                        st.success("Analysis complete!")
                        st.markdown(f"## 🐦 {common_name}")
                        st.markdown(f"*{scientific_name}*")

                        confidence = result.get("confidence", "Not provided")
                        st.metric("AI identification confidence", confidence)

                        habitat_col, diet_col = st.columns(2)
                        with habitat_col:
                            with st.container(border=True):
                                st.markdown("### 🌳 Habitat")
                                st.write(result.get("habitat", "Information not available."))
                        with diet_col:
                            with st.container(border=True):
                                st.markdown("### 🍃 Diet")
                                st.write(result.get("diet", "Information not available."))

                        st.markdown("### 🔎 Key characteristics")
                        characteristics = result.get("characteristics", [])
                        if isinstance(characteristics, list) and characteristics:
                            for item in characteristics:
                                st.markdown(f"- {item}")
                        else:
                            st.write("No characteristics were provided.")

                        st.markdown("### 💡 Interesting facts")
                        facts = result.get("interesting_facts", [])
                        if isinstance(facts, list) and facts:
                            for fact in facts:
                                st.markdown(f"- {fact}")
                        else:
                            st.write("No additional facts were provided.")

                        notes = result.get("notes", "")
                        if notes:
                            st.info(f"Identification note: {notes}")

                        with st.expander("View AI response (JSON)"):
                            st.json(result)

                except ValueError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    # Avoid displaying credentials or internal request details.
                    st.error(
                        "The bird analysis could not be completed. Please check "
                        "your internet connection and Groq API key, then try again."
                    )
                    with st.expander("Technical error details"):
                        st.code(f"{type(exc).__name__}: {exc}")

st.divider()
st.caption(
    "BirdLens AI • Powered by Streamlit and Groq. "
    "Species identification may be uncertain when photographs are unclear."
)
