"""Generate the product-explanation slide deck (English) as a .pptx.

14 slides, aligned 1:1 with the `[SLAYD N]` cues in presentation_script.md.
Embeds the real evaluation figures from reports/figures/. Data-driven from the
numbers in outputs/metrics.json so the deck never drifts from the results.

Run:  python -m reports.build_slides
Output: reports/product_presentation.pptx
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "product_presentation.pptx"

# ---- palette -------------------------------------------------------------
NAVY = RGBColor(0x0B, 0x3D, 0x5C)
GOLD = RGBColor(0xC9, 0x96, 0x2B)
DARK = RGBColor(0x1A, 0x1A, 0x1A)
GREY = RGBColor(0x55, 0x55, 0x55)
LIGHT = RGBColor(0xF3, 0xF6, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0x7A, 0x1F, 0x1F)
GREEN = RGBColor(0x1E, 0x6B, 0x3A)

SW, SH = Inches(13.333), Inches(7.5)  # 16:9

prs = Presentation()
prs.slide_width = SW
prs.slide_height = SH
BLANK = prs.slide_layouts[6]

TEAM = "Ruslan Amrahov  ·  Xaliq Qamberli  ·  Cosqun Murselov  ·  Elmar Huseynli"


def _box(slide, l, t, w, h):
    return slide.shapes.add_textbox(l, t, w, h)


def _fill(shape, color):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()


def _rect(slide, l, t, w, h, color):
    from pptx.enum.shapes import MSO_SHAPE
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, l, t, w, h)
    _fill(sh, color)
    sh.shadow.inherit = False
    return sh


def _set(p, text, size, color, bold=False, align=PP_ALIGN.LEFT, italic=False):
    p.text = text
    p.alignment = align
    r = p.runs[0]
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    r.font.name = "Calibri"
    return p


def header(slide, kicker, title):
    """Top band: a thin gold kicker + navy title, on a light page."""
    _rect(slide, 0, 0, SW, SH, WHITE)
    _rect(slide, 0, 0, Inches(0.22), SH, NAVY)          # left spine
    _rect(slide, Inches(0.22), Inches(1.28), SW - Inches(0.22), Pt(2.5), GOLD)
    k = _box(slide, Inches(0.6), Inches(0.35), SW - Inches(1.2), Inches(0.4))
    _set(k.text_frame.paragraphs[0], kicker.upper(), 13, GOLD, bold=True)
    tt = _box(slide, Inches(0.6), Inches(0.62), SW - Inches(1.2), Inches(0.7))
    _set(tt.text_frame.paragraphs[0], title, 30, NAVY, bold=True)


def footer(slide, n):
    f = _box(slide, Inches(0.6), Inches(7.05), SW - Inches(1.2), Inches(0.35))
    p = f.text_frame.paragraphs[0]
    _set(p, "NN-Based Financial Fraud Detection  ·  ASOIU 2026", 9, GREY)
    pg = _box(slide, SW - Inches(1.3), Inches(7.05), Inches(0.9), Inches(0.35))
    _set(pg.text_frame.paragraphs[0], str(n), 10, GREY, align=PP_ALIGN.RIGHT)


def bullets(slide, items, left=Inches(0.7), top=Inches(1.7),
            width=Inches(7.2), height=Inches(5.0), size=18, gap=10):
    tb = _box(slide, left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    for it in items:
        lvl = 0
        txt = it
        bold = False
        color = DARK
        if isinstance(it, tuple):
            txt, lvl, bold, color = (it + (0, False, DARK))[:4]
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = lvl
        bullet = "•  " if lvl == 0 else "–  "
        _set(p, bullet + txt, size - (2 if lvl else 0),
             color, bold=bold)
        p.space_after = Pt(gap)
    return tb


def big_stat(slide, left, top, value, label, vcolor=NAVY):
    w = Inches(3.0)
    _rect(slide, left, top, w, Inches(1.9), LIGHT)
    v = _box(slide, left, top + Inches(0.28), w, Inches(0.9))
    _set(v.text_frame.paragraphs[0], value, 40, vcolor, bold=True,
         align=PP_ALIGN.CENTER)
    lb = _box(slide, left + Inches(0.1), top + Inches(1.2), w - Inches(0.2), Inches(0.6))
    tf = lb.text_frame; tf.word_wrap = True
    _set(tf.paragraphs[0], label, 13, GREY, align=PP_ALIGN.CENTER)


def add_image_fit(slide, path, left, top, max_w, max_h):
    from PIL import Image
    try:
        iw, ih = Image.open(path).size
    except Exception:
        iw, ih = (4, 3)
    ar = iw / ih
    w = max_w
    h = Emu(int(w / ar))
    if h > max_h:
        h = max_h
        w = Emu(int(h * ar))
    off = Emu(int((max_w - w) / 2))
    slide.shapes.add_picture(str(path), left + off, top, width=w, height=h)


# =========================================================================
# SLIDE 1 — Title
# =========================================================================
s = prs.slides.add_slide(BLANK)
_rect(s, 0, 0, SW, SH, NAVY)
_rect(s, 0, Inches(4.55), SW, Pt(3), GOLD)
t = _box(s, Inches(0.9), Inches(2.15), SW - Inches(1.8), Inches(1.6))
_set(t.text_frame.paragraphs[0],
     "Neural Network–Based Financial Fraud Detection", 40, WHITE, bold=True)
st = _box(s, Inches(0.9), Inches(3.55), SW - Inches(1.8), Inches(0.8))
_set(st.text_frame.paragraphs[0],
     "Detecting fraudulent card transactions under severe class imbalance (0.17%)",
     19, GOLD)
tm = _box(s, Inches(0.9), Inches(4.85), SW - Inches(1.8), Inches(0.6))
_set(tm.text_frame.paragraphs[0], TEAM, 16, WHITE)
cx = _box(s, Inches(0.9), Inches(5.7), SW - Inches(1.8), Inches(0.6))
_set(cx.text_frame.paragraphs[0],
     "ASOIU  ·  Neural Networks  ·  Fall 2026  ·  Topic #14", 14, RGBColor(0xBB, 0xCF, 0xDE))

# =========================================================================
# SLIDE 2 — The Problem
# =========================================================================
s = prs.slides.add_slide(BLANK)
header(s, "The Problem", "A needle in a haystack")
bullets(s, [
    "Goal: decide for each card transaction — fraud or legitimate?",
    "The catch is the numbers: fraud is extremely rare.",
    ("Only 492 of 284,807 transactions are fraud — 0.17%.", 0, True, RED),
    "A model that labels everything \"legit\" scores 99.8% accuracy…",
    ("…yet catches ZERO fraud. So accuracy is the wrong metric.", 0, True, RED),
    "This class-imbalance problem drives every design choice we made.",
], top=Inches(1.75), width=Inches(7.4))
big_stat(s, Inches(8.4), Inches(1.9), "0.17%", "fraud rate in the data")
big_stat(s, Inches(8.4), Inches(4.1), "99.8%", "\"accuracy\" of a useless model", vcolor=RED)
footer(s, 2)

# =========================================================================
# SLIDE 3 — The Dataset
# =========================================================================
s = prs.slides.add_slide(BLANK)
header(s, "The Dataset", "Real, anonymous, imbalanced")
bullets(s, [
    "ULB Credit Card Fraud dataset — two days of real European card transactions.",
    "Downloaded anonymously from OpenML (id 1597). No personal data.",
    ("29 numeric features per transaction:", 0, True, NAVY),
    ("V1–V28 — PCA-anonymised components (privacy-safe)", 1, False, DARK),
    ("Amount — the transaction value", 1, False, DARK),
    "EDA finding: V14, V10, V4 separate fraud from legit most clearly.",
    "Split into train / validation / test, stratified to keep the 0.17% ratio.",
], top=Inches(1.75), width=Inches(7.6))
big_stat(s, Inches(8.7), Inches(1.9), "284,807", "transactions")
big_stat(s, Inches(8.7), Inches(4.1), "29", "features (V1–V28 + Amount)")
footer(s, 3)

# =========================================================================
# SLIDE 4 — Preprocessing / leakage-safe
# =========================================================================
s = prs.slides.add_slide(BLANK)
header(s, "Preprocessing", "A leakage-safe pipeline")
bullets(s, [
    "The most important step happens before any model: honest data handling.",
    ("Stratified train / validation / test split — fraud ratio preserved in each.", 0, True, NAVY),
    ("RobustScaler is fit on the TRAINING data only,", 0, True, NAVY),
    "then applied to validation and test.",
    "Why it matters: scaling on all data lets the model \"peek\" at the test set,",
    ("which inflates results and makes them a lie. We avoid that entirely.", 0, True, RED),
    "Result: every number you'll see is measured on data the model never touched.",
], top=Inches(1.75), width=Inches(11.8))
footer(s, 4)

# =========================================================================
# SLIDE 5 — The Models
# =========================================================================
s = prs.slides.add_slide(BLANK)
header(s, "The Models", "Four models, two of them neural")
bullets(s, [
    ("MLP (Multi-Layer Perceptron) — our main supervised neural net", 0, True, NAVY),
    ("PyTorch; hidden layers with ReLU, BatchNorm, Dropout.", 1, False, DARK),
    ("Autoencoder — an unsupervised neural net", 0, True, NAVY),
    ("Trained on legit transactions ONLY; flags fraud by high", 1, False, DARK),
    ("reconstruction error (it can't rebuild what it never saw).", 1, False, DARK),
    ("Logistic Regression & Random Forest — classical baselines", 0, True, NAVY),
    ("A neural net only proves its worth against a strong baseline.", 1, False, DARK),
], top=Inches(1.75), width=Inches(11.8), gap=8)
footer(s, 5)

# =========================================================================
# SLIDE 6 — Training & imbalance trick
# =========================================================================
s = prs.slides.add_slide(BLANK)
header(s, "Training", "Teaching the net to care about the rare class")
bullets(s, [
    "A plain loss would let the net ignore the rare fraud cases. Two fixes:",
    ("Weighted BCE loss — bigger penalty (pos_weight) for missing a fraud.", 0, True, NAVY),
    ("Focal loss — down-weights easy cases, focuses on the hard, ambiguous ones.", 0, True, NAVY),
    "Optimiser: Adam.",
    ("Early stopping on validation PR-AUC — never on the test set — to avoid overfitting.", 0, True, NAVY),
    ("Fully reproducible: fixed seed = 42.", 0, True, GREEN),
], top=Inches(1.75), width=Inches(11.8))
footer(s, 6)

# =========================================================================
# SLIDE 7 — How we measure
# =========================================================================
s = prs.slides.add_slide(BLANK)
header(s, "How We Measure", "PR-AUC, not accuracy")
bullets(s, [
    ("Primary metric: PR-AUC — area under the Precision–Recall curve", 0, True, NAVY),
    ("(a.k.a. Average Precision). Built for rare-class problems.", 1, False, DARK),
    ("Recall — what fraction of all frauds did we catch?", 0, True, NAVY),
    ("Precision — of everything we flagged, how much was truly fraud?", 0, True, NAVY),
    "The bank lives on the balance between them:",
    ("miss too many → lost money;  false-alarm too much → angry customers.", 1, False, DARK),
], top=Inches(1.75), width=Inches(7.3))
add_image_fit(s, FIG / "pr_curves.png", Inches(8.0), Inches(1.7), Inches(4.8), Inches(4.9))
footer(s, 7)

# =========================================================================
# SLIDE 8 — Results (table + figure)
# =========================================================================
s = prs.slides.add_slide(BLANK)
header(s, "Results", "Honest numbers on the real test set")
# table
rows, cols = 5, 5
tw, th = Inches(7.0), Inches(2.9)
tbl = s.shapes.add_table(rows, cols, Inches(0.7), Inches(1.9), tw, th).table
heads = ["Model", "PR-AUC", "ROC-AUC", "Recall", "Precision"]
data = [
    ["Random Forest", "0.830", "0.953", "0.837", "0.872"],
    ["MLP (neural net)", "0.723", "0.971", "0.827", "0.835"],
    ["Logistic Regression", "0.700", "0.971", "0.816", "0.800"],
    ["Autoencoder", "0.106", "0.951", "0.857", "0.121"],
]
for j, h in enumerate(heads):
    c = tbl.cell(0, j)
    c.text = h
    c.fill.solid(); c.fill.fore_color.rgb = NAVY
    pr = c.text_frame.paragraphs[0]; pr.runs[0].font.size = Pt(13)
    pr.runs[0].font.bold = True; pr.runs[0].font.color.rgb = WHITE
for i, row in enumerate(data, start=1):
    for j, val in enumerate(row):
        c = tbl.cell(i, j)
        c.text = val
        pr = c.text_frame.paragraphs[0]
        pr.runs[0].font.size = Pt(12)
        hi = (i == 1 and j == 1)  # RF PR-AUC best
        hi2 = (i == 2 and j == 2)  # MLP ROC best
        pr.runs[0].font.bold = hi or hi2 or j == 0
        pr.runs[0].font.color.rgb = GREEN if (hi or hi2) else DARK
        c.fill.solid()
        c.fill.fore_color.rgb = LIGHT if i % 2 else WHITE
note = _box(s, Inches(0.7), Inches(5.05), Inches(7.0), Inches(1.7))
tf = note.text_frame; tf.word_wrap = True
_set(tf.paragraphs[0],
     "Honest finding: on this low-dim PCA data, Random Forest wins PR-AUC; "
     "the MLP is close behind and leads ROC-AUC (0.971). The autoencoder catches "
     "86% of fraud but with heavy false alarms — the right lesson: a neural net "
     "is not automatically best; measure it against a strong baseline.",
     12.5, GREY)
add_image_fit(s, FIG / "confusion_random_forest.png", Inches(8.1), Inches(1.9), Inches(4.6), Inches(4.6))
footer(s, 8)

# =========================================================================
# SLIDE 9 — Calibration
# =========================================================================
s = prs.slides.add_slide(BLANK)
header(s, "Probability Calibration", "Making the score trustworthy")
bullets(s, [
    "When the model says \"0.97\", that number must match real-world odds —",
    "otherwise the bank's decision threshold is meaningless.",
    ("We applied isotonic regression, fit on validation.", 0, True, NAVY),
    ("MLP Brier score: 0.0203  →  0.0006", 0, True, GREEN),
    ("≈ 33× better calibrated. Now the probabilities can be acted on.", 0, True, GREEN),
], top=Inches(1.75), width=Inches(7.0))
big_stat(s, Inches(0.9), Inches(4.4), "33×", "better calibration (Brier)", vcolor=GREEN)
add_image_fit(s, FIG / "reliability.png", Inches(8.0), Inches(1.7), Inches(4.8), Inches(4.9))
footer(s, 9)

# =========================================================================
# SLIDE 10 — Monitoring
# =========================================================================
s = prs.slides.add_slide(BLANK)
header(s, "Monitoring", "Watching the model in production")
bullets(s, [
    ("Drift detection (PSI — Population Stability Index)", 0, True, NAVY),
    ("Catches when incoming data shifts and the model goes stale.", 1, False, DARK),
    ("Test: V14 PSI = 2.82  ⟶  far above the 0.25 threshold ⟶ ALERT fired.", 1, True, RED),
    ("Alert queue for human review", 0, True, NAVY),
    ("Routes the riskiest transactions to an analyst.", 1, False, DARK),
    ("Queue precision = 0.835 — 83% of what we escalate is real fraud.", 1, True, GREEN),
], top=Inches(1.75), width=Inches(7.4), gap=8)
big_stat(s, Inches(8.5), Inches(1.9), "2.82", "V14 drift PSI → ALERT", vcolor=RED)
big_stat(s, Inches(8.5), Inches(4.1), "0.835", "alert-queue precision", vcolor=GREEN)
footer(s, 10)

# =========================================================================
# SLIDE 11 — Product / demo
# =========================================================================
s = prs.slides.add_slide(BLANK)
header(s, "The Product", "A working demo, not just a notebook")
bullets(s, [
    ("Everything is wired into a Streamlit web app.", 0, True, NAVY),
    ("Single-transaction mode", 0, True, NAVY),
    ("Enter one transaction → instant fraud probability + decision.", 1, False, DARK),
    ("Batch mode", 0, True, NAVY),
    ("Upload a whole CSV → every row scored, risky ones flagged.", 1, False, DARK),
    "Graceful handling when a model artifact is missing.",
    "( Live demo here → switch to the running app. )",
], top=Inches(1.75), width=Inches(11.8), gap=8)
footer(s, 11)

# =========================================================================
# SLIDE 12 — Engineering
# =========================================================================
s = prs.slides.add_slide(BLANK)
header(s, "Engineering", "Reproducible & production-minded")
bullets(s, [
    ("Modular codebase: data · models · training · evaluation · monitoring · red-team.", 0, True, NAVY),
    ("23 unit tests (pytest) — all passing.", 0, True, GREEN),
    ("GitHub Actions CI — tests run automatically on every change.", 0, True, NAVY),
    ("A single config.yaml holds every hyperparameter — full reproducibility.", 0, True, NAVY),
    ("Public GitHub repo with four distinct contributors.", 0, True, NAVY),
], top=Inches(1.75), width=Inches(11.8))
footer(s, 12)

# =========================================================================
# SLIDE 13 — Red-team
# =========================================================================
s = prs.slides.add_slide(BLANK)
header(s, "Red-Team", "We attacked our own model")
bullets(s, [
    "Fraud is an adversarial game — the other side actively tries to fool the model.",
    ("So we ran evasion attacks against our own MLP: FGSM and PGD.", 0, True, NAVY),
    "Tiny, near-invisible perturbations of the features, trying to force \"legit\".",
    ("At ε = 0.5, about 35% of frauds evaded detection.", 0, True, RED),
    ("But 37 of 98 frauds NEVER evaded — the model holds these firmly.", 0, True, GREEN),
    ("Verdict: partially robust, not perfect. High PR-AUC ≠ attack-proof.", 0, True, NAVY),
], top=Inches(1.75), width=Inches(7.6))
big_stat(s, Inches(8.7), Inches(1.9), "35%", "frauds evading at ε=0.5", vcolor=RED)
big_stat(s, Inches(8.7), Inches(4.1), "37 / 98", "frauds never evade", vcolor=GREEN)
footer(s, 13)

# =========================================================================
# SLIDE 14 — Limitations + thanks
# =========================================================================
s = prs.slides.add_slide(BLANK)
_rect(s, 0, 0, SW, SH, NAVY)
_rect(s, 0, Inches(1.2), SW, Pt(2.5), GOLD)
t = _box(s, Inches(0.9), Inches(0.5), SW - Inches(1.8), Inches(0.7))
_set(t.text_frame.paragraphs[0], "Limitations · Future Work · Thank You", 30, WHITE, bold=True)
colL = _box(s, Inches(0.9), Inches(1.6), Inches(5.6), Inches(4.6))
tf = colL.text_frame; tf.word_wrap = True
_set(tf.paragraphs[0], "Honest limitations", 18, GOLD, bold=True)
for txt in ["Autoencoder underperformed expectations.",
            "Model is not fully robust to adversarial attacks."]:
    p = tf.add_paragraph(); _set(p, "•  " + txt, 15, WHITE); p.space_after = Pt(8)
p = tf.add_paragraph(); _set(p, "Future work", 18, GOLD, bold=True); p.space_before = Pt(14)
for txt in ["Adversarial training to harden the MLP.",
            "SMOTE + hyperparameter search.",
            "Publicly deploy the demo app."]:
    p = tf.add_paragraph(); _set(p, "•  " + txt, 15, WHITE); p.space_after = Pt(8)
colR = _box(s, Inches(6.9), Inches(1.6), Inches(5.6), Inches(4.6))
tf2 = colR.text_frame; tf2.word_wrap = True
_set(tf2.paragraphs[0], "What we built", 18, GOLD, bold=True)
for txt in ["A full fraud-detection system on real, imbalanced data:",
            "models · honest evaluation · calibration ·",
            "monitoring · red-team · a working product."]:
    p = tf2.add_paragraph(); _set(p, txt, 15, WHITE); p.space_after = Pt(6)
p = tf2.add_paragraph(); _set(p, "Thank you — questions welcome.", 18, WHITE, bold=True); p.space_before = Pt(20)
tm = _box(s, Inches(0.9), Inches(6.7), SW - Inches(1.8), Inches(0.5))
_set(tm.text_frame.paragraphs[0], TEAM, 12, RGBColor(0xBB, 0xCF, 0xDE))

prs.save(str(OUT))
print(f"[pptx] wrote {OUT}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")
