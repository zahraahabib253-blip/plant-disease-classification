# 🌿 Plant Disease Classification (Apple Leaves)

تصنيف صور أوراق التفاح إلى 4 فئات باستخدام Transfer Learning مع PyTorch وResNet18.

## 📋 نظرة عامة

| العنصر | التفاصيل |
|---|---|
| **المهمة** | تصنيف صور (Image Classification) |
| **عدد الفئات** | 4: `healthy`, `multiple_diseases`, `rust`, `scab` |
| **المعمارية** | ResNet18 (مُدرّب مسبقًا على ImageNet) |
| **الإطار (Framework)** | PyTorch |
| **الداتا** | Plant Pathology - Apple Dataset (Kaggle) |

## 📁 مصدر البيانات

- ملف `train.csv` يحتوي على عمود `image_id` + أعمدة one-hot لأربع فئات.
- مجلد صور منفصل (غير مقسّم إلى فولدرات فئات، لذلك تم بناء `Dataset` مخصص بدل `ImageFolder`).
- تقسيم البيانات: 80% تدريب / 20% تحقق (`train_test_split` مع `stratify`).

## 🧠 المعمارية والتدريب

1. **Feature Extraction**: تجميد كل طبقات ResNet18، واستبدال الطبقة الأخيرة (`fc`) بـ:
   ```python
   nn.Sequential(
       nn.Dropout(0.3),
       nn.Linear(in_features, 4)
   )
   ```
2. **Fine-tuning**: فك تجميد `layer4` فقط، بمعدلي تعلم مختلفين:
   - `layer4`: `1e-5`
   - `fc`: `1e-4`
3. **معالجة عدم توازن الفئات**: أوزان يدوية (Manual Class Weights) داخل `CrossEntropyLoss` — وزن أعلى لفئة `multiple_diseases` (الأقل عينات).
4. **Data Augmentation** (على بيانات التدريب فقط): `RandomHorizontalFlip`, `RandomRotation(15)`, `ColorJitter`.
5. **حجم الصور**: 150×150.
6. **عدد الـ Epochs**: 10، مع حفظ أفضل نموذج بناءً على أقل `val_loss` → `best_model.pth`.

## 📊 التقييم

- **Classification Report** (precision / recall / f1 لكل فئة).
- **Confusion Matrix** لتحديد أكثر الفئات التي يتم الخلط بينها.

## 🚀 تشغيل تطبيق الاستدلال (Streamlit)

### المتطلبات

```bash
pip install streamlit torch torchvision pillow
```

### التشغيل

1. تأكد إن ملف `best_model.pth` موجود بنفس مجلد `app.py`.
2. شغّل:
   ```bash
   streamlit run app.py
   ```
3. ارفع صورة ورقة تفاح من المتصفح، واضغط "تصنيف الصورة" لرؤية النتيجة ونسب الثقة لكل فئة.

## 📌 ملاحظات ونقاط تحتاج انتباه

- **مسار الصور**: تأكد إن `image_folder` بالنوتبوك يشاور فعليًا على مجلد الصور الصحيح (سواء على Drive أو من كاجل)، لتفادي `FileNotFoundError`.
- **الـ Optimizer**: يُفضّل تعريفه خارج أي حلقة تكرار وليس بداخلها، لضمان وضوح الكود وعدم إعادة إنشائه بدون داعٍ.
- **خطوات مستقبلية مقترحة**: تجربة CNN من الصفر للمقارنة مع Transfer Learning، وتجربة معماريات أخرى (EfficientNet مثلاً).

## 🗂️ هيكل الملفات المتوقع

```
project/
├── README.md
├── app.py
├── best_model.pth
└── Plant_Disease_Classification.ipynb
```
