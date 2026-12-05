# Təqdimat Çıxış Mətni

## Neyron Şəbəkə Əsaslı Maliyyə Fırıldaqçılığının Aşkarlanması

**ASOIU — Neyron Şəbəkələr fənni, Payız 2026 · Mövzu #14**

**Komanda:** Ruslan Amrahov · Xaliq Qəmbərli · Coşqun Mürsəlov · Elmar Hüseynli

---

### Bu sənəd necə istifadə olunur

Bu — səhnədə **danışılacaq mətndir** (söz-söz oxumaq üçün deyil, dayaq nöqtəsi kimi). Dörd nəfərin arasında bölünüb. Hər bölmənin başında **hansı slaydın ekranda olmalı olduğu** `[SLAYD N]` şəklində göstərilib (slaydlar `product_presentation.pptx` faylındadır, ingiliscədir).

- Təxmini ümumi vaxt: **8–10 dəqiqə**
- Ruslan açılışı və yekunu edir (komanda lideri); qalan üç nəfər öz texniki hissəsini izah edir.
- **Texniki terminlər** (PR-AUC, MLP, autoencoder, FGSM və s.) ingiliscə saxlanılır — slaydlarla uyğun olsun deyə.

> **Vacib məsləhət:** Hər kəs yalnız öz hissəsini deyil, bütün layihəni başa düşməlidir. Müəllim sualı istənilən nəfərə verə bilər. Sual-cavab üçün bölgü: adversarial / red-team → Ruslan; modellərin daxili işi → Xaliq; metrikalar, kalibrasiya, monitorinq → Coşqun; tətbiq, demo, CI → Elmar.

---

## 1. RUSLAN AMRAHOV — Açılış, Problem və Dataset

*(təxminən 2 dəqiqə)*

**[SLAYD 1 — Title]**

Salam. Mən Ruslan Amrahov. Komandamız — Xaliq, Coşqun, Elmar və mən — bu layihədə neyron şəbəkələrlə **maliyyə fırıldaqçılığının (kart fırıldaqçılığının) aşkarlanması** məsələsi üzərində işləmişik. Bu gün sizə həm problemi, həm qurduğumuz modelləri, həm də real nəticələri göstərəcəyik.

**[SLAYD 2 — The Problem]**

Problem sadə səslənir: bir kart əməliyyatına baxıb "bu fırıldaqdırmı, yoxsa təmizdir?" deyə qərar vermək. Amma əsl çətinlik rəqəmlərdədir. İşlətdiyimiz real datasetdə **284 min əməliyyatdan cəmi 492-si fırıldaqdır** — yəni **0.17%**. Mində iki belə. 

Bu "class imbalance" (sinif balanssızlığı) problemidir və o, hər şeyi dəyişir. Niyə? Çünki model heç nə öyrənmədən, sadəcə "hamısı təmizdir" desə, **99.8% dəqiqlik (accuracy)** alır — amma bir dənə də fırıldaq tutmur. Deməli bizim üçün **accuracy yararsız metrikdir**. Bunu daha sonra Coşqun daha ətraflı açacaq.

**[SLAYD 3 — The Dataset]**

İşlətdiyimiz dataset — **ULB Credit Card Fraud** dataseti (Brüssel Universiteti), Avropada iki günlük real kart əməliyyatları. OpenML platformasından **anonim** şəkildə yüklədik; heç bir şəxsi məlumat yoxdur.

Hər əməliyyatın **29 ədədi əlaməti (feature)** var: `V1`–`V28` — bunlar məxfilik üçün artıq **PCA ilə anonimləşdirilmiş** komponentlərdir — və bir də **`Amount`** (məbləğ). Mən datanı analiz edərkən (EDA) gördüm ki, bir neçə komponent — məsələn `V14`, `V10`, `V4` — fırıldaq əməliyyatlarında təmizlərdən aydın şəkildə fərqlənir. Bu, modelin tutacağı "siqnaldır".

Datanı necə təmizləyib üç hissəyə — train / validation / test — böldüyümüzü, və modelləri indi Xaliq izah edəcək. Buyur, Xaliq.

---

## 2. XALIQ QƏMBƏRLİ — Yanaşma və Modellər

*(təxminən 2.5 dəqiqə)*

**[SLAYD 4 — Preprocessing & Leakage-Safe Pipeline]**

Təşəkkür, Ruslan. Mən Xaliq. Modelləri və onların öyrədilməsini mən izah edəcəyəm.

Model qurmamışdan əvvəl ən vacib addım — **"leakage" (məlumat sızması) olmayan** data hazırlığıdır. Datanı stratifikasiya ilə üçə böldük: **train, validation, test** — və hər üçündə fırıldaq nisbətini eyni saxladıq. Ən kritik detal: miqyaslamanı (`RobustScaler`) **yalnız train hissəsinin üzərində "fit" etdik**, sonra validation və test-ə tətbiq etdik. Əgər bütün datanı birlikdə miqyaslasaydıq, model test haqqında gizli məlumat "görərdi" və nəticələr saxta çıxardı. Biz bundan qaçdıq.

**[SLAYD 5 — The Models]**

Dörd model qurduq, ikisi neyron şəbəkə, ikisi müqayisə üçün klassik baza:

1. **MLP (Multi-Layer Perceptron)** — bizim əsas nəzarətli (supervised) neyron şəbəkəmiz. PyTorch-da yazılıb, gizli qatlar, `ReLU`, `BatchNorm` və `Dropout` ilə.
2. **Autoencoder** — **nəzarətsiz (unsupervised)** neyron şəbəkə. Maraqlı ideya budur: onu **yalnız təmiz əməliyyatlarla** öyrədirik. O, təmiz əməliyyatı sıxıb yenidən qurmağı öyrənir. Fırıldaq gələndə isə onu düzgün yenidən qura bilmir — bu **"reconstruction error" (bərpa xətası)** yüksək olur və biz bunu anomaliya siqnalı kimi istifadə edirik.
3. **Logistic Regression** və **Random Forest** — klassik baza modelləri. Niyə? Çünki neyron şəbəkənin əsl dəyərini yalnız onu güclü baza ilə müqayisə edəndə görmək olar.

**[SLAYD 6 — Training & The Imbalance Trick]**

İndi ən vacib hissə — balanssızlıqla necə mübarizə apardıq. Modelə sadəcə adi loss funksiyası versəydik, o, nadir fırıldaq nümunələrini sadəcə "yox sayardı". Ona görə iki texnika işlətdik:

- **Weighted BCE loss** — fırıldaq nümunələrinin səhvinə daha böyük "cəza çəkisi" (`pos_weight`) veririk, çünki onlar nadirdir.
- **Focal loss** — modelin artıq asanlıqla tutduğu nümunələri arxa plana atıb, **çətin, qarışıq nümunələrə** diqqəti yönəldir.

Öyrətmədə `Adam` optimizatoru işlətdik və **"early stopping"** tətbiq etdik — yəni modeli test metrikasına görə yox, **validation PR-AUC** ən yaxşı olan nöqtədə dayandırdıq ki, "overfitting" olmasın. Bütün nəticələr `seed=42` ilə **təkrarlana biləndir**.

İndi bu modellər nə qədər yaxşı işlədi? Bunu Coşqun danışacaq.

---

## 3. COŞQUN MÜRSƏLOV — Nəticələr, Kalibrasiya və Monitorinq

*(təxminən 2.5 dəqiqə)*

**[SLAYD 7 — How We Measure (PR-AUC)]**

Təşəkkür, Xaliq. Mən Coşqun. Qiymətləndirmə və nəticələr mənim hissəmdir.

Ruslan dedi ki, accuracy burada yararsızdır. Bəs nə işlədirik? Əsas metrikamız — **PR-AUC**, yəni **Precision–Recall əyrisinin altındakı sahə** (həm də "Average Precision" adlanır). Bu metrik məhz nadir sinifə — fırıldaqlara — fokuslanır və balanssız məsələlərdə düzgün ölçüdür.

İki anlayış: **Recall** — bütün fırıldaqların neçə faizini tutduq; **Precision** — "fırıldaq" dediklərimizin neçə faizi həqiqətən fırıldaq idi. Bank üçün ikisi arasında balans vacibdir: çox buraxsan — pul itirirsən; çox yanlış həyəcan — müştərini qıcıqlandırırsan.

**[SLAYD 8 — Results]**

Real test datasında (56 min əməliyyat, 98 fırıldaq) nəticələr belədir — və biz **dürüst** nəticə veririk:

| Model | PR-AUC | ROC-AUC | Recall | Precision |
|---|---|---|---|---|
| **Random Forest** | **0.830** | 0.953 | 0.837 | 0.872 |
| **MLP (neyron şəbəkə)** | 0.723 | **0.971** | 0.827 | 0.835 |
| Logistic Regression | 0.700 | 0.971 | 0.816 | 0.800 |
| Autoencoder | 0.106 | 0.951 | 0.857 | 0.121 |

Dürüst qeyd: bu konkret datada (artıq PCA ilə emal olunmuş, aşağı ölçülü tabular data) **Random Forest ən yaxşı PR-AUC verdi**. MLP isə ona çox yaxındır və **ROC-AUC-da birincidir (0.971)**. Autoencoder isə bütün fırıldaqların 86%-ni tutsa da, çox yanlış həyəcan verir — amma bir **nəzarətsiz** model üçün bu normaldır və dəyərli bir dərsdir: neyron şəbəkə həmişə "sehrli həll" deyil, onu güclü baza ilə müqayisə etmək lazımdır.

**[SLAYD 9 — Probability Calibration]**

Bir vacib təkmilləşdirmə — **ehtimal kalibrasiyası**. Model "0.97 fırıldaqdır" deyəndə, bu rəqəm əsl ehtimala uyğun olmalıdır — yoxsa bankın qərar həddi (threshold) etibarsız olur. Biz validation üzərində **isotonic regression** tətbiq etdik. Nəticə: MLP-nin **Brier score**-u (kalibrasiya xətası) **0.0203-dən 0.0006-ya** düşdü — təxminən **33 dəfə** yaxşılaşma. İndi modelin verdiyi ehtimala etibar etmək olar.

**[SLAYD 10 — Monitoring (Drift & Alerts)]**

Son hissəm — model işə düşəndən sonra **nəzarət**. İki şey qurduq:

- **Drift aşkarlanması (PSI — Population Stability Index):** gələn datanın paylanması dəyişibsə, modelin "köhnəldiyini" tuturuq. Test etdik: `V14` üzrə PSI **2.82** çıxdı — bu, həddi (0.25) çox-çox aşır və sistem avtomatik **ALERT** verdi.
- **Həyəcan növbəsi (alert queue):** ən riskli əməliyyatları insan yoxlaması üçün növbəyə qoyuruq. Bu növbənin **precision-u 0.835** — yəni yoxlamaya göndərdiklərimizin 83%-i həqiqətən fırıldaqdır. Bu, analitikin vaxtına hörmətdir.

İndi bütün bunları real, istifadə oluna bilən məhsula necə çevirdiyimizi Elmar göstərəcək.

---

## 4. ELMAR HÜSEYNLİ — Məhsul, Demo və İnfrastruktur

*(təxminən 1.5 dəqiqə)*

**[SLAYD 11 — The Product: Live Demo]**

Təşəkkür, Coşqun. Mən Elmar. Modeldən **real məhsul** düzəltmək mənim hissəmdir.

Bütün bu işi bir **Streamlit veb-tətbiqinə** bağladıq. İki rejimi var:
1. **Tək əməliyyat** — istifadəçi bir əməliyyatın əlamətlərini daxil edir, tətbiq dərhal fırıldaq ehtimalını və qərarı qaytarır.
2. **Toplu (batch) rejim** — bütöv bir CSV faylını yükləyirsən, tətbiq hər sətri qiymətləndirib riskli olanları işarələyir.

*(Əgər canlı demo varsa: burada ekranı tətbiqə keçir və bir nümunə göstər.)*

**[SLAYD 12 — Engineering & Reproducibility]**

Bu, sadəcə bir notebook deyil — **mühəndislik baxımından ciddi** bir layihədir:

- Tam **modul struktur**: data, models, training, evaluation, monitoring, red-team ayrı-ayrı modullardır.
- **23 test** (`pytest`) — hamısı keçir.
- **GitHub Actions CI** — hər dəyişiklikdə testlər avtomatik işləyir.
- Bütün parametrlər **tək `config.yaml`** faylında — reproduktivlik üçün.
- Hər şey **PUBLIC GitHub repo**-da, dörd nəfərin ayrıca töhfəsi ilə.

İndi Ruslan təhlükəsizlik tərəfini və yekunu danışacaq.

---

## 5. RUSLAN AMRAHOV — Red-Team (Adversarial) və Yekun

*(təxminən 1.5 dəqiqə)*

**[SLAYD 13 — Red-Team: Attacking Our Own Model]**

Yenidən mən, Ruslan. Son bir hissə — bəlkə də ən maraqlısı.

Fırıldaqçılıq **düşmən (adversarial) mühitdir** — qarşı tərəf modeli aldatmağa çalışan canlı insandır. Ona görə biz **öz modelimizə hücum etdik**. Bu, "red-team" yanaşmasıdır.

İki klassik evasion (yayınma) hücumu işlətdik — **FGSM** və **PGD**: əməliyyatın əlamətlərinə çox kiçik, hiss olunmayan dəyişikliklər edib modeli "bu təmizdir" deməyə məcbur etməyə çalışdıq. Nəticələr:

- Kiçik təhriflə (ε=0.5) fırıldaqların **35%-i** modeldən yayına bildi.
- Amma **98 fırıldaqdan 37-si heç bir halda yayına bilmədi** — model bunları möhkəm tutur.

Nəticə: modelimiz **qismən möhkəmdir**, amma ideal deyil. Bu, real dünyada vacib bir dərsdir — bir model yüksək PR-AUC verə bilər, amma yenə də hücuma həssas ola bilər.

**[SLAYD 14 — Limitations, Future Work & Thank You]**

Dürüst məhdudiyyətlərimiz:
- Autoencoder gözlədiyimizdən zəif çıxdı.
- Model adversarial hücumlara tam dözümlü deyil.

Gələcək iş:
- **Adversarial training** — modeli hücum nümunələri ilə öyrədib möhkəmləndirmək.
- **SMOTE** və hiperparametr axtarışı.
- Demo tətbiqini ictimai şəkildə yerləşdirmək.

Yekun olaraq: real, balanssız datada tam bir fırıldaq-aşkarlama sistemi qurduq — modellər, dürüst qiymətləndirmə, kalibrasiya, monitorinq, red-team və işlək bir məhsul. Diqqətinizə görə təşəkkür edirik. Suallarınızı gözləyirik.

---

*Hazırlanıb: ASOIU Neyron Şəbəkələr layihəsi · Komanda: Ruslan Amrahov, Xaliq Qəmbərli, Coşqun Mürsəlov, Elmar Hüseynli.*
