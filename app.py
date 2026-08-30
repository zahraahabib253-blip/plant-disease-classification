import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# ---------------------------------------------------------------
# إعدادات عامة
# ---------------------------------------------------------------
st.set_page_config(page_title="Plant Disease Classifier", page_icon="🌿", layout="centered")

CLASSES = ["healthy", "multiple_diseases", "rust", "scab"]
CLASSES_AR = {
    "healthy": "سليمة 🌱",
    "multiple_diseases": "أمراض متعددة ⚠️",
    "rust": "صدأ (Rust) 🍂",
    "scab": "جرب (Scab) 🍃",
}

MODEL_PATH = "best_model.pth"
IMG_SIZE = 150


# ---------------------------------------------------------------
# تحميل الموديل (مرة واحدة فقط بفضل الكاش)
# ---------------------------------------------------------------
@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, len(CLASSES)),
    )
    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ]
)


def predict(image: Image.Image, model: nn.Module):
    img_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
    return CLASSES[pred_idx], probs.numpy()


# ---------------------------------------------------------------
# واجهة المستخدم
# ---------------------------------------------------------------
st.title("🌿 تصنيف أمراض أوراق التفاح")
st.write("ارفع صورة ورقة تفاح، وسيتوقع النموذج حالتها.")

try:
    model = load_model()
except FileNotFoundError:
    st.error(
        f"لم يتم العثور على ملف الموديل `{MODEL_PATH}`. "
        "تأكد إنه موجود بنفس مجلد هذا التطبيق."
    )
    st.stop()

uploaded_file = st.file_uploader("اختر صورة", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="الصورة المرفوعة", use_container_width=True)

    if st.button("تصنيف الصورة"):
        with st.spinner("جاري التحليل..."):
            label, probs = predict(image, model)

        st.success(f"**النتيجة المتوقعة:** {CLASSES_AR[label]}")

        st.subheader("نسب الثقة لكل فئة:")
        for cls, p in zip(CLASSES, probs):
            st.write(f"{CLASSES_AR[cls]}")
            st.progress(float(p))
            st.caption(f"{p * 100:.2f}%")
