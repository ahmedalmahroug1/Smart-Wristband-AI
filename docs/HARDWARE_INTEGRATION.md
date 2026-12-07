# عقد الاتصال بين الهاردوير والسوفتوير

هذه مواصفات الواجهة المطلوبة من الفريق؛ ليست ادعاءً بأن دارة أو لوحة
محددة قد اجتازت الاختبار. يجب ضبط معدل العينات والمقاييس الفعلية
ومواضع الأقطاب وفق بروتوكول طبي وإلكتروني آمن. لا توصل أجهزة تجريبية
غير معزولة إلى الأشخاص أو شبكة الكهرباء.

## 1. المدخلات

| الحقل | النوع | الوحدة/الدلالة |
|---|---|---|
| ecg_1, ecg_2 | قائمة أعداد متساوية الطول | ECG بقيم فيزيائية متسقة، مفضّل mV |
| ppg | قائمة بطول ECG نفسه، أو null | موجة PPG؛ ليست SpO₂ |
| fs | عدد صحيح | المعدل الفعلي، 125 Hz افتراضي |
| start_sample | عدد صحيح غير سالب | عداد العينة منذ بداية الجلسة |
| percent | عدد 0–100 | قراءة SpO₂ من حساس مخصص |
| signal_valid | true/false/null | حالة جودة قراءة الحساس |
| sample_index | عدد صحيح | توقيت قراءة SpO₂ من ساعة العينات نفسها |

مرّر عينات ECG وPPG من نفس الساعة بقيم متزامنة. لا ترسل القناتين في
دفعتين مختلفتين، ولا تحول فراغًا إلى صفر. عند غياب قناة أو عينة أرسل
null؛ البرنامج يرفض/يؤجل التحليل وفق مسار الجودة. مواضع أقطاب ECG
الفعلية يجب أن تكون مناسبة للموجات التي دُرّب عليها النموذج؛ سجل
مواضعها ومقاييس ADC واختبرها قبل عرض النسب كنتائج للجهاز.

## 2. النقل

Serial USB بسرعة 460800 baud افتراضيًا؛ JSONL (سطر JSON واحد لكل
رسالة منتهٍ بمحرف newline). عادة ترسل 125 عينة في الثانية في كل
دفعة. المثال الآتي للتوضيح فقط، طول الدفعة الفعلي أكبر:

~~~jsonl
{"type":"samples","fs":125,"start_sample":0,"ecg_1":[0.12,0.13],"ecg_2":[0.08,0.09],"ppg":[0.42,0.43]}
{"type":"samples","fs":125,"start_sample":2,"ecg_1":[0.14,0.15],"ecg_2":[0.10,0.12],"ppg":[0.44,0.45]}
{"type":"spo2","sample_index":3,"percent":98,"signal_valid":true}
{"type":"reset"}
~~~

لا ترسل reset بعد كل دفعة؛ فقط عند بدء جلسة أو إعادة تشغيل العداد.
تُرفض الدفعات المتداخلة والمكررة. فجوة عينة تعيد تجميع النافذة.
انقطاع التدفق 5 ثوان يخرج STREAM_STALE، وعدم تحديث الأكسجين 10
ثوان يخرج STALE_READING. هذه حدود برمجية لا عتبات طبية.

## 3. التشغيل واختيار النسخة

~~~powershell
python wristband_stream.py --port COM3 --baud 460800 --fs 125
python -m experiments_v3.wristband_v3 --ecg v2 --bp v4_selected --port COM3 --fs 125
python -m experiments_v3.wristband_v3 --ecg v3 --bp v4_selected --port COM3 --fs 125
~~~

الأمر الأول هو V2 الافتراضي المحفوظ، الثاني يجرب الضغط المحسن فقط،
والثالث يجرب مرشح ECG V3 أيضًا. استخدم --port للاتصال الحقيقي، أو
احذفه وسلّم السطور عبر stdin من أي برنامج. في Windows يمكن تشغيل
جسر SerialPort دون pyserial:

~~~powershell
.\run_wristband_serial.ps1 -Port COM3 -Ecg v2 -Bp v4_selected
~~~

كل المخرجات JSONL على stdout؛ افصلها عن stderr.

| type | الدلالة والحقول الرئيسية |
|---|---|
| ecg_preliminary | قرار سريع؛ beats، time_seconds، preliminary_abnormal، abnormal_probability، provisional=true؛ ليس حكمًا طبيًا نهائيًا |
| ecg | القرارات المؤكدة الجديدة، beats، abnormal، heart_rate_bpm، وقت آخر عينة؛ V3 يضيف research_beat_type |
| ecg_preliminary_resolution | V3 فقط: beat_id، CONFIRMED أو REVISED أو EXPIRED_UNCONFIRMED |
| blood_pressure | systolic_mmHg، diastolic_mmHg، calibrated، status، alerts_enabled=false |
| oxygen_saturation | spo2_percent، status، signal_quality، notification_level |
| stream_status / error | حالة التدفق أو خطأ الإدخال |

يجب عدم عد القرار الأولي والنهائي مرتين. في V3 اربط معرف النبضة
بالقرار، وفي V2 يمكن الربط بزمن النبضة والجلسة ضمن 100 ms. لا
تعرض تقديرات الضغط القديمة بعد فشل الجودة، ولا تستخدم ضغطًا أو
تصنيفًا تلقائيًا لإطلاق خدمات الطوارئ.

## 4. معايرة الضغط

المعايرة اختيارية، باستخدام قراءة كفة مرجعية من الشخص نفسه ونافذة
ECG/PPG متزامنة معها. لا تستخدم إزاحة صفرية وهمية. على API Python:

~~~python
from experiments_v3.wristband_v3 import WristbandV3

stream = WristbandV3(use_new_ecg=False, bp_version="v4_selected")
# ecg_1, ecg_2, ppg: real aligned reference-window arrays.
# ref_sbp, ref_dbp: measured reference values, NOT model predictions.
ref = stream.engine.bp.calibrate_from_cuff(
    ecg_1, ppg, ref_sbp, ref_dbp, ecg_2, fs=125
)
stream.bp_calibration = ref
# Optional additional references from the same person and same lead:
# stream.bp_calibration = stream.engine.bp.combine_calibrations([ref, ref2])
~~~

لا تحفظ معايرات الأفراد في GitHub. تمسح المعايرة عند بدء جلسة جديدة
في المسار V3. ملفات المعايرة الاختيارية يمكن تمريرها بـ --calibration
وفق النسخة نفسها. لا تخلط بين V2/V3/V4 أو أشخاص مختلفين.

## 5. التأكسج والاختبار الميداني

أكسجين مستقل، يعتمد على القراءة التي يعطيها الحساس. القواعد البرمجية
تستخدم الحدود النموذجية 95%، ≤92% و≤90% للتنبيه الاسترشادي، دون
تأكيد حالة طارئة أو إجراء طبي. راجع المراجع وحدود الاعتماد.

قبل الاعتماد الهندسي: تحقق من إرسال أكثر من 120 ثانية دون فقد العينات،
قارن إشارات القناتين بجهاز مرجعي وفق إجراءات آمنة، اختبر الحساسية للحركة
وسوء التلامس والقراءات الناقصة، وقارن الضغط بكفة معتمدة وSpO₂ بمرجع
مناسب. لا يقدم المشروع حاليًا تحققًا بشريًا أو سريريًا.
