# =========================================================
# نظام تحليل النصوص العربية - نسخة الرابط الدائم (Render)
# نفس كود الكولاب، مع حذف أجزاء الكولاب فقط (pip و Google Drive)
# =========================================================
import os
import re
import base64
import pandas as pd
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import shutil
import gradio as gr
from huggingface_hub import HfApi, hf_hub_download

nltk.download('stopwords', quiet=True)

# المعالجة المبدئية للنصوص (نفس دالة الكولاب بالضبط)
# 1. تجهيز قائمة Stop Words
arabic_stop_words = set(stopwords.words('arabic'))
arabic_stop_words = arabic_stop_words - {'ليس','الا','إلا','بدون','غير','ما','لن','لم','لا','ليست','ليسوا','بلا','دون','بل','كل','عن'}

# 2. إنشاء دالة المعالجة المبدئية
def preprocess_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # 3. استبدال الروابط بشكل دائم برمز موحد
    text = re.sub(r'https?://\S+|www\.\S+','URL',text,flags=re.IGNORECASE)

    # 4. إزالة التشكيل
    text = re.sub(r'[\u064B-\u065F\u0670]', '', text)

    # 5. إزالة التطويل
    text = re.sub(r'ـ', '', text)

    # 6. تقليل تكرار الحروف
    text = re.sub(r'(.)\1{2,}', r'\1', text)

    # 7. توحيد الحروف العربية (Normalization)
    text = re.sub(r'[أإآٱ]', 'ا', text)
    text = re.sub(r'ى', 'ي', text)
    text = re.sub(r'ه\b', 'ة', text)

    #8. توحيد الأرقام واستبدالها برمز موحد
    text = text.translate(str.maketrans('٠١٢٣٤٥٦٧٨٩','0123456789'))
    text = re.sub(r'\d+','NUM',text)

    #9. إزالة الرموز وعلامات الترقيم
    text = re.sub(r'[^\w\s]', ' ', text)

    #10. توحيد المسافات
    text = re.sub(r'\s+', ' ', text).strip()

    #11. تقسيم النص إلى كلمات (Tokenization)
    tokens = text.split()

    #12. إزالة كلمات التوقف (Stop Words)
    tokens = [
        word for word in tokens
        if word not in arabic_stop_words
    ]
    return ' '.join(tokens)


# ---------------------------------------------------------
# قراءة البيانات وتدريب النموذج النهائي (NB + TF-IDF Uni+Bi)
# ---------------------------------------------------------
df_clean = pd.read_csv('dataset_train_updated.csv')[['text', 'topic', 'trust']].copy()
df_test = pd.read_excel('Combined_Test_Set.xlsx').rename(columns={
    'النص': 'text', 'التصنيف': 'topic', 'الموثوقية': 'trust', 'مصدر البيانات': 'source'
})[['text', 'topic', 'trust']].copy()

df_clean['processed_text'] = df_clean['text'].apply(preprocess_text)
df_test['processed_text'] = df_test['text'].apply(preprocess_text)
texts_train = df_clean['processed_text']
texts_test = df_test['processed_text']

tfidf_bi_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X_train_tfidf_bi = tfidf_bi_vectorizer.fit_transform(texts_train)

final_topic_model = MultinomialNB()
final_topic_model.fit(X_train_tfidf_bi, df_clean['topic'])
final_trust_model = MultinomialNB()
final_trust_model.fit(X_train_tfidf_bi, df_clean['trust'])

# ---------------------------------------------------------
# التصحيحات (تنحفظ في ملف داخل الـ Space)
# ---------------------------------------------------------
# التصحيحات تنحفظ بشكل دائم في مستودع بيانات خاص على Hugging Face
# (يحتاج إضافة HF_TOKEN في إعدادات الـ Space > Secrets)
CORRECTION_FILE = 'corrections.csv'
HF_TOKEN = os.environ.get('HF_TOKEN')
api = None
DATASET_REPO = None
if HF_TOKEN:
    try:
        api = HfApi(token=HF_TOKEN)
        owner = os.environ.get('SPACE_AUTHOR_NAME') or api.whoami()['name']
        DATASET_REPO = f'{owner}/corrections'
        api.create_repo(DATASET_REPO, repo_type='dataset', private=True, exist_ok=True)
        try:
            path = hf_hub_download(DATASET_REPO, CORRECTION_FILE, repo_type='dataset',
                                   token=HF_TOKEN, force_download=True)
            shutil.copy(path, CORRECTION_FILE)
        except Exception:
            pass  # ما فيه تصحيحات محفوظة للحين
    except Exception as e:
        print('تعذر الربط مع مستودع التصحيحات:', e)
        api = None
else:
    print('تنبيه: HF_TOKEN غير موجود، التصحيحات بتنحفظ مؤقتًا فقط')

if os.path.exists(CORRECTION_FILE):
    corrections = pd.read_csv(CORRECTION_FILE).to_dict('records')
else:
    corrections = []

topic_labels = sorted(df_clean['topic'].unique())
trust_labels = sorted(df_clean['trust'].unique())

def format_results(topic_val, trust_val):
    return (
        f'<div class="result-card-box">'
        f'  <div class="result-sub">تصنيف المجال</div>'
        f'  <div class="result-main">{topic_val}</div>'
        f'</div>'
        f'<div class="result-card-box">'
        f'  <div class="result-sub">درجة الموثوقية</div>'
        f'  <div class="result-main">{trust_val}</div>'
        f'</div>'
    )

def predict_text(user_text):
    if not user_text or not user_text.strip():
        empty_html = format_results("سيظهر التصنيف هنا", "ستظهر الدرجة هنا")
        return empty_html, "—", "—"

    processed = preprocess_text(user_text)
    vector = tfidf_bi_vectorizer.transform([processed])

    topic_result = str(final_topic_model.predict(vector)[0])
    trust_result = str(final_trust_model.predict(vector)[0])

    results_html = format_results(topic_result, trust_result)
    return results_html, topic_result, trust_result

def show_correction_box():
    return gr.update(visible=True)

def save_correction(user_text, current_topic, current_trust, correct_topic, correct_trust):
    if not user_text or not user_text.strip() or correct_topic is None or correct_trust is None:
        return "⚠️ تأكدي من إدخال النص واختيار التصنيف والموثوقية الصحيحة.", pd.DataFrame(corrections)

    corrections.append({
        "text": user_text.strip(),
        "predicted_topic": current_topic,
        "predicted_trust": current_trust,
        "topic": correct_topic,
        "trust": correct_trust
    })

    pd.DataFrame(corrections).to_csv(CORRECTION_FILE, index=False, encoding="utf-8-sig")
    msg = f"✅ تم حفظ التصحيح بنجاح! إجمالي التصحيحات المحفوظة: {len(corrections)}"

    # رفع ملف التصحيحات للمستودع عشان ما ينمسح
    if api is not None:
        try:
            api.upload_file(path_or_fileobj=CORRECTION_FILE, path_in_repo=CORRECTION_FILE,
                            repo_id=DATASET_REPO, repo_type='dataset',
                            commit_message='تصحيح جديد')
        except Exception as e:
            print('تعذر رفع التصحيحات:', e)
            msg += " (تنبيه: انحفظ مؤقتًا فقط)"
    return msg, pd.DataFrame(corrections)

def retrain():
    global tfidf_bi_vectorizer, final_topic_model, final_trust_model, acc_score

    if len(corrections) == 0:
        return "ℹ️ لا توجد تصحيحات محفوظة لإعادة التدريب."

    new_texts = [preprocess_text(c["text"]) for c in corrections]
    new_topics = [c["topic"] for c in corrections]
    new_trusts = [c["trust"] for c in corrections]

    all_texts = list(texts_train) + new_texts * 5
    all_topics = list(df_clean.loc[texts_train.index, "topic"]) + new_topics * 5
    all_trusts = list(df_clean.loc[texts_train.index, "trust"]) + new_trusts * 5

    tfidf_bi_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    X_all = tfidf_bi_vectorizer.fit_transform(all_texts)

    final_topic_model = MultinomialNB()
    final_topic_model.fit(X_all, all_topics)

    final_trust_model = MultinomialNB()
    final_trust_model.fit(X_all, all_trusts)

    X_test_new = tfidf_bi_vectorizer.transform(texts_test)
    y_test_topic = df_test["topic"]
    y_test_trust = df_test["trust"]

    topic_acc = accuracy_score(y_test_topic, final_topic_model.predict(X_test_new))
    trust_acc = accuracy_score(y_test_trust, final_trust_model.predict(X_test_new))
    acc_score = round(((topic_acc + trust_acc) / 2) * 100, 2)

    return (
        f"🎉 تمت إعادة التدريب بنجاح (عدد التصحيحات: {len(corrections)})\n"
        f"• دقة تصنيف المجال: {topic_acc*100:.2f}%\n"
        f"• دقة درجة الموثوقية: {trust_acc*100:.2f}%\n"
        f"• المتوسط العام للدقة: {acc_score}%"
    )

# أول ما يشتغل التطبيق: يتعلم من كل التصحيحات المحفوظة سابقًا
if len(corrections) > 0:
    print(retrain())


robot_img = ''
if os.path.exists('IMG_0726.jpeg'):
    with open('IMG_0726.jpeg', 'rb') as f:
        robot_img = base64.b64encode(f.read()).decode()

custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');

.gradio-container {
    direction: rtl !important;
    text-align: right !important;
    font-family: 'Cairo', sans-serif !important;
    background: linear-gradient(180deg, #faeef6 0%, #f3f0fc 55%, #f5f3ff 100%) !important;
    color: #2b1844 !important;
    max-width: 1050px !important;
    margin: 0 auto !important;
    padding: 28px 18px 50px 18px !important;
}

/* تثبيت لون العناوين والـ labels بالبنفسجي الغامق والوصف بالبنفسجي المتوسط */
.gradio-container .prose,
.gradio-container .prose h1,
.gradio-container .prose h2,
.gradio-container .prose h3,
.gradio-container .prose h4,
.gradio-container label span {
    color: #2b1844 !important;
    opacity: 1 !important;
}

.gradio-container .prose p {
    color: #5c5470 !important;
    opacity: 1 !important;
}

.hero-badge {
    font-size: 14px;
    font-weight: 700;
    color: #4c2882;
    margin-bottom: 6px;
}

.hero-visual-box {
    background: rgba(255, 255, 255, 0.75);
    border: 1px solid #ffffff;
    border-radius: 22px;
    padding: 18px;
    text-align: center;
    box-shadow: 0 10px 25px rgba(91, 44, 142, 0.08);
    font-size: 42px;
    line-height: 1.2;
}

.hero-visual-caption {
    font-size: 13px;
    font-weight: 700;
    color: #4c2882;
    margin-top: 6px;
}

.ui-card {
    background: #ffffff !important;
    border-radius: 24px !important;
    padding: 22px !important;
    box-shadow: 0 10px 28px rgba(91, 44, 142, 0.06) !important;
    border: 1px solid rgba(255, 255, 255, 0.95) !important;
}

textarea {
    background: #faf9fd !important;
    border: 1.5px solid #e6e2f0 !important;
    border-radius: 16px !important;
    color: #2b1844 !important;
    font-size: 15px !important;
}

textarea:focus {
    border-color: #7c3aed !important;
    background: #ffffff !important;
}

/* الأزرار */
#predict-btn {
    background: #5b2c8e !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 14px !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    padding: 10px 18px !important;
}

#predict-btn:hover {
    background: #482073 !important;
}

#example-btn {
    background: #f3effb !important;
    color: #3f2763 !important;
    border: 1px solid #e4daf5 !important;
    border-radius: 14px !important;
    font-weight: 700 !important;
    font-size: 14px !important;
}

#wrong-btn {
    background: #fff1f2 !important;
    color: #be123c !important;
    border: 1.5px solid #fda4af !important;
    border-radius: 14px !important;
    font-weight: 800 !important;
    font-size: 14px !important;
}

#wrong-btn:hover {
    background: #ffe4e6 !important;
    border-color: #f43f5e !important;
}

#save-btn {
    background: #5b2c8e !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 14px !important;
    font-weight: 800 !important;
    font-size: 16px !important;
    padding: 12px 20px !important;
    width: 100% !important;
}

#save-btn:hover {
    background: #482073 !important;
}

#retrain-btn {
    background: #5b2c8e !important;
    color: #ffffff !important;
    border: 1px solid #5b2c8e !important;
    border-radius: 14px !important;
    font-weight: 700 !important;
}

.correction-section-card {
    background: #ffffff !important;
    border-radius: 24px !important;
    padding: 22px !important;
    margin-top: 14px !important;
    box-shadow: 0 10px 28px rgba(91, 44, 142, 0.06) !important;
    border: 1px solid #efe9fa !important;
}

.ui-card {
    --block-background-fill: #f3effb;
    --background-fill-primary: #f3effb;
    --background-fill-secondary: #f3effb;
    --block-title-background-fill: #5b2c8e;
    --block-title-text-color: #ffffff;
    --block-label-background-fill: #5b2c8e;
    --block-label-text-color: #ffffff;
}

.gradio-container .ui-card .block,
.gradio-container .ui-card .form {
    background: #f3effb !important;
    border: 1px solid #e4daf5 !important;
    border-radius: 18px !important;
}

.gradio-container .ui-card label span,
.gradio-container .ui-card [data-testid="block-info"] {
    background: #5b2c8e !important;
    color: #ffffff !important;
    border-radius: 10px !important;
    padding: 4px 12px !important;
}

.gradio-container input, .gradio-container ul.options li {
    color: #2b1844 !important;
    -webkit-text-fill-color: #2b1844 !important;
}

.gradio-container {
    --input-background-fill: #f3effb !important;
    --background-fill-primary: #f3effb !important;
    --body-text-color: #2b1844 !important;
}

/* تنسيق قسم سجل التصحيحات وإعادة تدريب النموذج */
#retrain-section {
    background: #f3effb !important;
    border: 1px solid #dfd3f5 !important;
    border-radius: 4px !important;
    color: #2b1844 !important;
}

#retrain-section .label-wrap,
#retrain-section .wrap,
#retrain-section > div {
    background: #f3effb !important;
    border-color: #dfd3f5 !important;
}

#retrain-section .label-wrap,
#retrain-section .label-wrap *,
#retrain-section summary,
#retrain-section summary * {
    color: #2b1844 !important;
}

/* جدول التصحيحات المحفوظة */
#retrain-section table,
#retrain-section thead,
#retrain-section tbody,
#retrain-section tr,
#retrain-section th,
#retrain-section td,
#retrain-section [role="grid"],
#retrain-section [role="row"],
#retrain-section [role="gridcell"],
#retrain-section [role="columnheader"] {
    background: #e9def8 !important;
    color: #4c2882 !important;
    border-color: #cdb8eb !important;
}

/* خلفية بوكس نتيجة إعادة التدريب */
#retrain-output,
#retrain-output.block,
#retrain-output > div,
#retrain-output .wrap,
#retrain-output .container,
#retrain-output .form {
    background: #f3effb !important;
    border-color: #dfd3f5 !important;
    --block-background-fill: #f3effb !important;
    --background-fill-primary: #f3effb !important;
    --background-fill-secondary: #f3effb !important;
}

/* عنوان نتيجة إعادة التدريب */
#retrain-output label,
#retrain-output label span {
    background: #5b2c8e !important;
    color: #ffffff !important;
    border-radius: 10px !important;
    padding: 4px 12px !important;
}

/* مساحة الكتابة نفسها */
#retrain-output textarea,
#retrain-output input {
    background: #faf9fd !important;
    color: #2b1844 !important;
    -webkit-text-fill-color: #2b1844 !important;
    border-color: #dfd3f5 !important;
}

/* خلفية الحاوية المحيطة بنتيجة إعادة التدريب */
#retrain-section div:has(#retrain-output) {
    background: #f3effb !important;
    border-color: #dfd3f5 !important;
}

/* بوكس نتيجة إعادة التدريب بنفسجي فاتح مثل خانات الجدول */
#retrain-output,
#retrain-output > div,
#retrain-output .wrap,
#retrain-output .container,
#retrain-output .form {
    background: #e9def8 !important;
    border-color: #cdb8eb !important;
}

/* عنوان نتيجة إعادة التدريب */
#retrain-output label,
#retrain-output label span {
    background: #e9def8 !important;
    color: #4c2882 !important;
    -webkit-text-fill-color: #4c2882 !important;
    border-color: #cdb8eb !important;
}

/* مساحة النتيجة الداخلية */
#retrain-output textarea,
#retrain-output input {
    background: #faf9fd !important;
    color: #2b1844 !important;
    -webkit-text-fill-color: #2b1844 !important;
    border-color: #cdb8eb !important;
}

/* استهداف عنوان جدول التصحيحات المحفوظة مباشرة */
.correction-table-label-dark,
.correction-table-label-dark label,
.correction-table-label-dark label span,
.correction-table-label-dark .label-wrap,
.correction-table-label-dark .label-wrap *,
.correction-table-label-dark [data-testid="block-info"],
.correction-table-label-dark [data-testid="block-info"] * {
    color: #4c2882 !important;
    -webkit-text-fill-color: #4c2882 !important;
}

/* استهداف عنوان التصحيحات المحفوظة وأيقونتي النسخ والتكبير */
#correction-table label,
#correction-table label *,
#correction-table .label-wrap,
#correction-table .label-wrap *,
#correction-table [data-testid="block-info"],
#correction-table [data-testid="block-info"] *,
#retrain-section .correction-table-label-dark label,
#retrain-section .correction-table-label-dark label * {
    color: #4c2882 !important;
    -webkit-text-fill-color: #4c2882 !important;
    opacity: 1 !important;
}

/* جعل أيقونتي النسخ والتكبير غامقتين بالكامل */
#retrain-section #correction-table button,
#retrain-section #correction-table button *,
#retrain-section #correction-table button svg,
#retrain-section #correction-table button svg *,
#retrain-section #correction-table button svg path,
#retrain-section #correction-table [role="button"],
#retrain-section #correction-table [role="button"] *,
#retrain-section #correction-table [role="button"] svg,
#retrain-section #correction-table [role="button"] svg *,
#retrain-section #correction-table [role="button"] svg path,
#retrain-section .correction-table-label-dark button,
#retrain-section .correction-table-label-dark button *,
#retrain-section .correction-table-label-dark button svg,
#retrain-section .correction-table-label-dark button svg *,
#retrain-section .correction-table-label-dark button svg path,
#retrain-section .correction-table-label-dark [role="button"],
#retrain-section .correction-table-label-dark [role="button"] *,
#retrain-section .correction-table-label-dark [role="button"] svg,
#retrain-section .correction-table-label-dark [role="button"] svg *,
#retrain-section .correction-table-label-dark [role="button"] svg path {
    color: #4c2882 !important;
    -webkit-text-fill-color: #4c2882 !important;
    stroke: #4c2882 !important;
    fill: none !important;
    opacity: 1 !important;
}

/* استثناء زر إعادة التدريب: يبقى بنفسجيًا غامقًا وكتابته بيضاء */
#retrain-section #retrain-btn,
#retrain-section #retrain-btn * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

"""

with gr.Blocks(title="نظام تحليل النصوص العربية") as demo:
    with gr.Row(equal_height=True):
        with gr.Column(scale=3):
            gr.Markdown('<div class="hero-badge">✦ نظام تحليل النصوص العربية</div>')
            gr.Markdown("# اكتشف ما وراء النص")
            gr.Markdown("حلّل النص العربي وتعرّف على مجاله ومستوى موثوقيته بكل سهولة.")
        with gr.Column(scale=1):
            gr.HTML(
                '<div class="hero-visual-box">'
                f'<img src= "data:image/jpeg;base64,{robot_img}" style="width:100%; max-width:320px; display:block; margin:0 auto 10px auto; border-radius:16px;">'
                '<div class="hero-visual-caption">تقرير التحليل الذكي</div>'
                '</div>'
            )

    with gr.Row(equal_height=True):
        with gr.Column(scale=1, elem_classes=["ui-card"]):
            gr.Markdown("### أدخل النص هنا")
            user_input = gr.Textbox(
                show_label=False,
                placeholder="اكتب النص العربي هنا...",
                lines=6
            )
            with gr.Row():
                predict_button = gr.Button("تحليل النص", elem_id="predict-btn")
                example_button = gr.Button("جرّب مثالاً", elem_id="example-btn")
                wrong_button = gr.Button("التصنيف خطأ ❌", elem_id="wrong-btn")

        with gr.Column(scale=1, elem_classes=["ui-card"]):
            gr.Markdown("### نتائج التحليل ")
            topic_out_box = gr.Textbox(label="تصنيف المجال", value="سيظهر التصنيف هنا", interactive=False)
            trust_out_box = gr.Textbox(label="درجة الموثوقية", value="ستظهر الدرجة هنا", interactive=False)

    current_topic_state = gr.State("—")
    current_trust_state = gr.State("—")

    with gr.Column(visible=False, elem_classes=["correction-section-card"]) as correction_box:
        gr.Markdown("### تصحيح نتائج التحليل")
        gr.Markdown("ساعدنا على تحسين دقة تصنيف النص من خلال تصحيح النتائج.")

        with gr.Column(elem_classes=["ui-card"]):
            gr.Markdown("#### نتائج التحليل الحالية")
            current_topic_box = gr.Textbox(label="تصنيف المجال", value="التصنيف الحالي", interactive=False)
            current_trust_box = gr.Textbox(label="درجة الموثوقية", value="الدرجة الحالية", interactive=False)

        with gr.Column(elem_classes=["ui-card"]):
            gr.Markdown("#### التصحيح المقترح")
            correct_topic = gr.Dropdown(
                choices=topic_labels,
                label="تصحيح المجال — اختر المجال الصحيح"
            )
            correct_trust = gr.Dropdown(
                choices=trust_labels,
                label="تصحيح الموثوقية — اختر درجة الموثوقية الصحيحة"
            )
            save_button = gr.Button("حفظ التصحيح", elem_id="save-btn")
            save_message = gr.Textbox(label="حالة الحفظ", interactive=False)

        with gr.Accordion("سجل التصحيحات وإعادة تدريب النموذج", open=False, elem_id="retrain-section"):
            correction_table = gr.Dataframe(
                label="التصحيحات المحفوظة",
                elem_id="correction-table",
                elem_classes=["correction-table-label-dark"]
            )
            retrain_button = gr.Button("إعادة تدريب النموذج الآن", elem_id="retrain-btn")
            retrain_output = gr.Textbox(label="نتيجة إعادة التدريب", lines=4, interactive=False, elem_id="retrain-output")

    def run_pred(text):
        _, t_pred, tr_pred = predict_text(text)
        return t_pred, tr_pred, t_pred, tr_pred, t_pred, tr_pred

    predict_button.click(
        fn=run_pred,
        inputs=user_input,
        outputs=[topic_out_box, trust_out_box, current_topic_state, current_trust_state, current_topic_box, current_trust_box]
    )

    example_button.click(
        fn=lambda: "أعلنت الجهات المختصة عن مبادرة جديدة لتطوير تطبيقات الذكاء الاصطناعي ودعم المحتوى الرقمي العربي.",
        inputs=None,
        outputs=user_input
    )

    wrong_button.click(
        fn=show_correction_box,
        inputs=None,
        outputs=correction_box
    )

    save_button.click(
        fn=save_correction,
        inputs=[user_input, current_topic_state, current_trust_state, correct_topic, correct_trust],
        outputs=[save_message, correction_table]
    )

    retrain_button.click(
        fn=retrain,
        inputs=None,
        outputs=retrain_output
    )

demo.launch(theme=gr.themes.Soft(), css=custom_css,
            server_name='0.0.0.0', server_port=int(os.environ.get('PORT', 7860)))
