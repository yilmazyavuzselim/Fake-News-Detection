# Doğal Dil İşleme ve Makine Öğrenmesi Yöntemleriyle Sahte Haber Tespiti: ISOT Veri Seti Üzerinde TF-IDF, Multinomial Naive Bayes ve Logistic Regression Karşılaştırması

## Kapak ve Proje Bilgileri

- **Proje Başlığı:** Doğal Dil İşleme ve Makine Öğrenmesi Yöntemleriyle Sahte Haber Tespiti (*Fake News Detection Using NLP and Machine Learning*)
- **Ders:** Doğal Dil İşleme — Dönem Projesi Raporu
- **Kurum:** Gazi Üniversitesi | Teknoloji Fakültesi | Bilgisayar Mühendisliği Bölümü
- **Hazırlayan:** Yavuz Selim Yılmaz
- **Teslim Tarihi:** 22.12.2026
- **Proje Deposu (GitHub):** https://github.com/yilmazyavuzselim/Fake-News-Detection

---

## Özet

Bu çalışmada, çevrim içi haber metinlerinin sahte (*Fake*) veya gerçek (*Real*) olarak sınıflandırılması problemi University of Victoria bünyesindeki ISOT Research Lab tarafından yayımlanan ISOT Fake News Dataset üzerinde deneysel olarak incelenmiştir. Orijinal veri setinde yer alan toplam 44.898 haber kaydı (`Fake.csv`: 23.481; `True.csv`: 21.417) üzerinde boş/boşluk satırlarının temizlenmesi, birebir kopya makalelerin elenmesi ve yalın metin normalizasyonu (HTML etiketlerinin ve URL bağlantılarının kaldırılması, küçük harfe dönüştürme, boşluk sadeleştirmesi) uygulanmış; toplam 6.314 kaydın çıkarılmasının ardından 38.584 tekil haberden oluşan temiz bir havuz elde edilmiştir. Sınıf dengesizliğinin model değerlendirmesini etkilememesi amacıyla `random_seed = 42` kullanılarak 5.000 Fake (`label = 1`) ve 5.000 Real (`label = 0`) olmak üzere 10.000 kayıttan oluşan dengeli çalışma veri seti oluşturulmuştur. Haber başlığı ile gövde metnini birleştiren `combined_text` girdisi, katmanlı (*stratified*) örnekleme ve `random_state = 42` ile %80 eğitim (8.000 kayıt) ve %20 test (2.000 kayıt) kümelerine ayrılmıştır. Veri sızıntısını (*data leakage*) önlemek için `TfidfVectorizer` (`ngram_range=(1, 2)`, `lowercase=True`, `max_features=100000`, `sublinear_tf=True`) yalnızca eğitim metinleri üzerinde eğitilmiş ve 20.096 unigram ile 79.904 bigramdan oluşan 100.000 boyutlu seyrek özellik uzayı çıkarılmıştır. Aynı TF-IDF matrisleri üzerinde iki klasik makine öğrenmesi modeli eğitilip dokunulmamış 2.000 kayıtlık test kümesinde karşılaştırılmıştır. Pozitif sınıfın Fake (`label = 1`) olarak tanımlandığı değerlendirmede **Multinomial Naive Bayes** 0,013934 saniye eğitim süresiyle **0,9610 Accuracy**, **0,9564 Fake Precision**, **0,9660 Fake Recall** ve **0,9612 Fake F1-score** (78 toplam hata: 44 FP, 34 FN) üretmiştir. **Logistic Regression** (`solver="liblinear"`, `max_iter=1000`, 5 iterasyonda yakınsama) ise 0,380967 saniye eğitim süresiyle **0,9800 Accuracy**, **0,9810 Fake Precision**, **0,9790 Fake Recall** ve **0,9800 Fake F1-score** (40 toplam hata: 19 FP, 21 FN) elde ederek toplam test hatasını %48,72 oranında azaltmıştır. Rapor kapsamında ayrıca geliştirilen sistemin ISOT derlemesindeki metin örüntülerini öğrenen denetimli bir metin sınıflandırıcı olduğu, bağımsız veya gerçek zamanlı bir doğruluk kontrol (*fact-checking*) mekanizması olmadığı ve yayıncı üslubu farklılıklarının sonuçlar üzerindeki etkisi eleştirel biçimde tartışılmıştır.

## Anahtar Kelimeler

Sahte Haber Tespiti (*Fake News Detection*), Doğal Dil İşleme (*Natural Language Processing*), Metin Sınıflandırma, TF-IDF, Unigram ve Bigram, Multinomial Naive Bayes, Logistic Regression, ISOT Veri Seti, Veri Sızıntısının Önlenmesi.

---

## 1. Giriş

Dijital haber yayıncılığının ve sosyal medya platformlarının yaygınlaşması, haber içeriklerinin geleneksel editoryal denetim süreçlerinden geçmeden çok kısa sürede geniş kitlelere ulaşmasına olanak tanımıştır. Bu hız ve erişim kolaylığı, kasıtlı olarak yanıltıcı veya doğrulanmamış bilgi içeren sahte haberlerin (*fake news*) kamuoyu algısını, toplumsal tartışmaları ve bilgi güvenliğini olumsuz etkilemesi sorununu beraberinde getirmiştir (Shu vd., 2017; Zhou & Zafarani, 2020). Günlük üretilen haber hacminin büyüklüğü karşısında yalnızca manuel uzman incelemesine dayanan denetim süreçleri ölçeklenebilirlik sınırına takılmakta; doğal dil işleme (*Natural Language Processing — NLP*) ve makine öğrenmesi tabanlı otomatik metin sınıflandırma yöntemleri önemli bir karar destek aracı olarak öne çıkmaktadır (Ahmed vd., 2017; Pérez-Rosas vd., 2018).

Sahte haber tespiti literatüründe yaklaşımlar genel olarak içerik/üslup tabanlı yöntemler, sosyal yayılım ağlarına dayalı yöntemler ve dış bilgi kaynaklarıyla kanıt doğrulayan (*fact-checking*) sistemler olmak üzere üç eksende incelenmektedir (Shu vd., 2017; Zhou & Zafarani, 2020). Yalnızca haber metnini girdi olarak kullanan içerik tabanlı sınıflandırma çalışmalarında ise kelime ve kelime öbeği (*n-gram*) istatistiklerini temsil eden TF-IDF vektörleri ile doğrusal karar sınırına sahip klasik makine öğrenmesi algoritmaları hem hesaplama verimliliği hem de yorumlanabilirlik açısından güçlü bir temel (*baseline*) oluşturmaktadır (Ahmed vd., 2018; Manning vd., 2008).

Bununla birlikte metin tabanlı sahte haber sınıflandırma çalışmalarında deneysel sonuçların güvenilirliğini belirleyen iki temel metodolojik husus bulunmaktadır. Birincisi, ham veri setlerinde sıklıkla rastlanan boş kayıtların ve farklı konu etiketleri altında tekrarlanan birebir kopya makalelerin ayrım öncesinde temizlenmemesidir; aynı haberin hem eğitim hem de test kümesine düşmesi yapay olarak şişirilmiş performans değerlerine yol açmaktadır. İkincisi ise özellik çıkarımı aşamasında TF-IDF sözlüğünün ve ters belge frekansı (*IDF*) ağırlıklarının tüm veri seti üzerinde hesaplanmasıyla oluşan veri sızıntısıdır (*data leakage*). Bu proje, ISOT Fake News Dataset üzerinde tekrarlanabilir veri temizliği, sızıntısız TF-IDF unigram+bigram özellik çıkarımı ve aynı deneysel koşullar altında eğitilen Multinomial Naive Bayes ile Logistic Regression modellerinin adil karşılaştırmasını sunmak üzere tasarlanmıştır.

---

## 2. Problem Tanımı ve Araştırma Soruları

Bu projede ele alınan problem, bir haber kaydının başlığı (`title`) ve gövde metninden (`text`) oluşan metinsel girdiyi kullanarak haberin veri setindeki iki hedef sınıftan hangisine ait olduğunu tahmin eden ikili denetimli metin sınıflandırma (*binary supervised text classification*) problemidir. Biçimsel olarak her haber belgesi $d_i$, başlık ve gövde metninin birleştirilmesiyle oluşturulan metin dizisini temsil etmek üzere amaç, eğitim kümesinden öğrenilen bir $f: \mathcal{D} \rightarrow \{0, 1\}$ sınıflandırma fonksiyonu aracılığıyla:

- **Pozitif sınıf (`label = 1`):** *Fake* (sahte haber sınıfı),
- **Negatif sınıf (`label = 0`):** *Real* (gerçek haber sınıfı)

etiket atamasını doğru ve genellenebilir biçimde gerçekleştirmektir.

Bilimsel çerçeveyi netleştirmek adına problemin sınırları başlangıçta açıkça tanımlanmalıdır: **Bu çalışma, bir haberdeki olgusal iddiaların dış dünya kanıtlarıyla doğru olup olmadığını araştıran bağımsız veya gerçek zamanlı bir doğrulama (*fact-checking*) sistemi değildir.** Kurulan modeller, yalnızca ISOT veri setindeki *Fake* ve *Real* sınıfları arasındaki kelime seçimi, kelime dizilimi ve editoryal üslup örüntülerini istatistiksel olarak ayırt etmeyi öğrenmektedir (Zhou & Zafarani, 2020).

Bu problem tanımı doğrultusunda çalışma aşağıdaki üç araştırma sorusuna yanıt aramaktadır:

1. **AS1 (Veri Kalitesi ve Ön İşleme):** Orijinal ISOT veri setinde boş kayıtların, URL-tabanlı içeriksiz satırların ve birebir kopya makalelerin oranı nedir; yalın ve deterministik bir ön işleme süreciyle sızıntı riski taşımayan dengeli bir çalışma veri seti nasıl oluşturulur?
2. **AS2 (Sınıflandırma Başarımı):** Yalnızca eğitim verisi üzerinde kurulan unigram + bigram TF-IDF özellik uzayında (100.000 özellik), olasılıksal **Multinomial Naive Bayes** ile ayrımcı (*discriminative*) **Logistic Regression** modelleri dokunulmamış test kümesinde hangi Accuracy, Precision, Recall ve F1-score değerlerine ulaşmaktadır?
3. **AS3 (Hata Yapısı ve Hesaplama Ödünleşimi):** İki modelin karmaşıklık matrislerindeki yanlış pozitif (*False Positive*: Real haberin Fake tahmin edilmesi) ve yanlış negatif (*False Negative*: Fake haberin Real tahmin edilmesi) dağılımları ile eğitim/tahmin süreleri arasında nasıl bir ödünleşim (*trade-off*) bulunmaktadır?

---

## 3. İlgili Çalışmalar ve Teorik Arka Plan

Metin sınıflandırma ve bilgi erişimi alanında belgelerin sayısal vektörlerle temsil edilmesinin temelini Spärck Jones (1972) tarafından ortaya konan ters belge frekansı (*Inverse Document Frequency — IDF*) düşüncesi ile Salton ve Buckley (1988) tarafından sistematikleştirilen TF-IDF ağırlıklandırma şeması oluşturmaktadır. Kelime torbası (*Bag-of-Words*) yaklaşımının kelime sırasını tamamen göz ardı etme kısıtını hafifletmek amacıyla ardışık kelime çiftlerini (*bigram*) sözlüğe ekleyen $n$-gram temsilleri, özellikle kalıplaşmış ifadelerin ve üslup ipuçlarının yakalanmasında yaygın biçimde kullanılmaktadır (Manning vd., 2008; Jurafsky & Martin, 2025).

Yüksek boyutlu ve seyrek metin vektörleri üzerinde çalışan klasik sınıflandırıcılar arasında iki model ailesi öne çıkmaktadır. Birincisi, belge içindeki terim frekanslarını çok terimli dağılımla modelleyen **Multinomial Naive Bayes** yaklaşımıdır; McCallum ve Nigam (1998) bu olay modelinin ikili (*Bernoulli*) Naive Bayes modeline kıyasla metin sınıflandırmada daha yüksek doğruluk sunduğunu göstermiştir. Bununla birlikte Rennie vd. (2003), Naive Bayes'in koşullu bağımsızlık varsayımının birbiriyle ilişkili terimlerde ağırlık birikimine yol açabildiğini ve logaritmik terim frekansı (*sublinear TF*) ile L2 normalizasyonunun metin temsilini dengeli hâle getirdiğini ortaya koymuştur. İkincisi ise özellik ağırlıklarını doğrudan koşullu sınıf olasılığını maksimize edecek biçimde ortaklaşa optimize eden L2-düzenlileştirmeli **Logistic Regression** modelidir; Fan vd. (2008) tarafından geliştirilen `LIBLINEAR` koordinat inişi çözücüsü, yüz binlerce boyutlu seyrek metin matrislerinde saniyenin altında yakınsama sağlamaktadır.

Sahte haber tespiti özelinde Shu vd. (2017) ve Zhou ile Zafarani (2020), haber metninin sözcüksel ve üslupsal örüntülerinin yanıltıcı içerikleri ayırt etmede güçlü sinyaller taşıdığını, ancak stil tabanlı sınıflandırma ile kanıt tabanlı doğrulamanın kavramsal olarak ayrılması gerektiğini vurgulamıştır. Kısa politik beyanları altı doğruluk düzeyinde etiketleyen LIAR veri setinden (Wang, 2017) ve çok alanlı sahte haber derlemelerinden (Pérez-Rosas vd., 2018) farklı olarak, Ahmed vd. (2017, 2018) tarafından oluşturulan **ISOT Fake News Dataset** tam metin haber makalelerine odaklanmakta ve TF-IDF + doğrusal sınıflandırıcıların tam metin üzerinde yüksek ayrıştırma gücü sunduğunu göstermektedir. Tablo 1 çalışmanın dayandığı temel literatürü özetlemektedir.

**Tablo 1. Sahte Haber Tespiti ve Klasik Metin Sınıflandırma Literatüründeki Temel Çalışmaların Özeti**

| Çalışma | Odak / Yöntem | Veri Seti / Kapsam | Temel Katkı ve Bu Çalışmayla İlişkisi |
| :--- | :--- | :--- | :--- |
| Spärck Jones (1972); Salton & Buckley (1988) | IDF özgüllüğü ve L2-normalize TF-IDF ağırlıklandırma | Bilgi erişimi derlemleri | Çalışmadaki TF-IDF vektör temsilinin matematiksel temeli. |
| McCallum & Nigam (1998) | Multinomial vs. Bernoulli Naive Bayes olay modelleri | Metin sınıflandırma derlemleri | Kelime tekrarlarını hesaba katan Multinomial NB seçimini temellendirir. |
| Rennie vd. (2003) | Naive Bayes varsayımları ve logaritmik TF dönüşümü | 20 Newsgroups, Industry Sector | `sublinear_tf=True` seçiminin ve ilişkili n-gram etkisinin kuramsal açıklaması. |
| Fan vd. (2008) | LIBLINEAR koordinat inişi çözücüsü | Yüksek boyutlu seyrek metinler | Logistic Regression modelinde kullanılan `solver="liblinear"` altyapısı. |
| Shu vd. (2017); Zhou & Zafarani (2020) | Sahte haber tespiti taksonomisi ve kuramsal çerçeve | Çoklu sosyal medya ve haber kaynakları | Üslup tabanlı metin sınıflandırma ile gerçek zamanlı *fact-checking* ayrımı. |
| Wang (2017); Pérez-Rosas vd. (2018) | Kısa beyan (LIAR) ve çok alanlı sahte haber sınıflandırması | PolitiFact (LIAR), çoklu haber alanları | Kaynak ve konu alanı değiştiğinde genelleme güçlüğünü ortaya koyar. |
| Ahmed vd. (2017, 2018) | N-gram TF-IDF ve klasik makine öğrenmesi karşılaştırması | ISOT Fake News Dataset | Çalışmada kullanılan ISOT veri setinin birincil akademik kaynağı. |

---

## 4. Veri Setinin Tanıtılması

Deneysel çalışmada University of Victoria bünyesindeki Information Security and Object Technology (ISOT) Research Lab tarafından derlenen resmî **ISOT Fake News Dataset** kullanılmıştır (Ahmed vd., 2017, 2018; ISOT Research Lab, 2022). Veri seti, aynı dört sütunlu şemaya (`title`, `text`, `subject`, `date`) sahip iki ayrı CSV dosyasından oluşmaktadır:

1. **`Fake.csv` (23.481 kayıt; 62.789.876 bayt):** Çeşitli güvenilmez haber siteleri ve politik bloglardan toplanmış, ağırlıklı olarak 2016–2017 dönemine ait haber metinlerini içerir. Konu (`subject`) dağılımı altı etiketten oluşmaktadır: `News` (9.050), `politics` (6.841), `left-news` (4.459), `Government News` (1.570), `US_News` (783) ve `Middle-east` (778).
2. **`True.csv` (21.417 kayıt; 53.582.940 bayt):** Doğrulanmış ana akım haber ajansı **Reuters** (`reuters.com`) üzerinden derlenmiş gerçek haber makalelerinden oluşur. Konu dağılımı iki etiketten oluşmaktadır: `politicsNews` (11.272) ve `worldnews` (10.145).

Orijinal veri seti toplam **44.898 kayıt** içermektedir. Metodolojik şeffaflık açısından veri setinin yapısal bir özelliğine dikkat çekilmelidir: `True.csv` kayıtları tek bir uluslararası haber ajansının (Reuters) kurumsal yazım standartlarını ve çoğu zaman `"WASHINGTON (Reuters) -"` biçimindeki ajans mahreç bilgisini taşırken, `Fake.csv` farklı blog ve alternatif sitelerden derlenmiştir. Ayrıca konu (`subject`) etiketleri iki dosya arasında hiç kesişmediğinden (`politicsNews`/`worldnews` yalnızca `True.csv` içinde yer alır), doğrudan sınıf etiketini sızdıracak `subject` ve `date` sütunları model girdisine kesinlikle dahil edilmemiş; yalnızca haber başlığı (`title`) ve haber metni (`text`) kullanılmıştır.

---

## 5. Veri Ön İşleme

Ham veri seti üzerinde `src/prepare_data.py` betiği aracılığıyla tek komutla yeniden üretilebilir, sade ve deterministik bir ön işleme hattı çalıştırılmıştır. Karmaşıklığı artıran ve kelime köklerini bozabilen gövdeleme (*stemming*), başkalaşım (*lemmatization*) veya ağır sözdizimsel işlemler bilinçli olarak uygulanmamıştır. Ön işleme adımları ve her adımda elenen kayıt sayıları aşağıda sıralanmıştır:

1. **Ham Boş ve Yalnızca Boşluk İçeren Kayıtların Elenmesi:** `pandas.isna()` kontrolünde her iki dosyada da `NaN` hücre bulunmamasına karşın, karakter düzeyinde yapılan incelemede `text` alanı yalnızca boşluk karakterinden (`" "`) oluşan `Fake.csv`'de **630**, `True.csv`'de **1** olmak üzere toplam **631** içeriksiz kayıt tespit edilerek çıkarılmıştır.
2. **Ham Birebir Kopya Makalelerin Tekilleştirilmesi:** Kenar boşlukları kırpılmış `(title, text)` çiftleri ile birebir aynı `text` gövdesine sahip tekrar kayıtları elenmiştir. Özellikle `Fake.csv` içinde aynı makalenin birden fazla `subject` kategorisi altında yeniden yayımlanması nedeniyle `Fake.csv`'den **5.402** (5.390 tam çift + 12 aynı gövde), `True.csv`'den **226** (221 tam çift + 5 aynı gövde) olmak üzere toplam **5.628** kopya kayıt kaldırılmıştır. Bu adım, aynı makalenin hem eğitim hem test kümesine düşerek veri sızıntısı yaratmasını engellemektedir.
3. **Temel Metin Temizliği:** Kalan makalelerin `title` ve `text` alanlarında sırasıyla HTML etiketleri (`<[^>]+>`), web adresleri (`http://`, `https://`, `www.`), kontrol karakterleri temizlenmiş; tüm metin küçük harfe dönüştürülmüş ve ardışık boşluklar tek boşluğa indirgenmiştir.
4. **Temizlik Sonrası Boş Kalan ve Kopya Kayıtların Kontrolü:** Yalnızca tek bir YouTube veya dış bağlantı URL'sinden oluşan ve metin temizliği sonrasında gövdesi ya da başlığı tamamen boş kalan `Fake.csv` içindeki **53** kayıt ile normalizasyon sonrası birebir aynı hâle gelen **2** kayıt (1 Fake, 1 Real) çıkarılmıştır. İki sınıf arasında (`Fake` ve `Real`) birebir metin çakışması kontrol edilmiş ve kesişimin **0** olduğu doğrulanmıştır.
5. **Dengeli 10.000 Kayıtlık Alt Kümenin Oluşturulması:** Temizlik sonrasında kalan **38.584** tekil haber havuzundan (17.395 Fake + 21.189 Real), `random_seed = 42` ile yerine koymadan 5.000 Fake (`label = 1`) ve 5.000 Real (`label = 0`) makale örneklenmiş, birleştirilmiş ve aynı tohumla karıştırılarak `data/processed/balanced_dataset_10000.csv` dosyasına kaydedilmiştir. Başlık ve metin `combined_text = title + " " + text` biçiminde birleştirilmiştir.

**Tablo 2. ISOT Veri Seti Temizleme, Tekilleştirme ve Dengeli Alt Küme Oluşturma İstatistikleri**

| İşlem Aşaması | Fake (`label = 1`) | Real (`label = 0`) | Toplam |
| :--- | ---: | ---: | ---: |
| **Orijinal Ham Kayıt Sayısı** | **23.481** | **21.417** | **44.898** |
| Elenen: Ham boş veya yalnızca boşluk içeren satırlar | -630 | -1 | -631 |
| Elenen: Ham birebir `(title, text)` kopyaları | -5.390 | -221 | -5.611 |
| Elenen: Farklı başlıklı birebir aynı `text` gövdesi | -12 | -5 | -17 |
| Elenen: URL/HTML temizliği sonrası boş kalan satırlar | -53 | 0 | -53 |
| Elenen: Normalizasyon sonrası birebir kopyalar | -1 | -1 | -2 |
| Sınıflar arası (`Fake` ∩ `Real`) metin çakışması | 0 | 0 | 0 |
| **Toplam Elenen Kayıt Sayısı** | **-6.086** | **-228** | **-6.314** |
| **Kalan Temiz ve Tekil Makale Havuzu** | **17.395** | **21.189** | **38.584** |
| **Nihai Dengeli Çalışma Veri Seti (`random_seed = 42`)** | **5.000 (%50,0)** | **5.000 (%50,0)** | **10.000 (%100,0)** |

Nihai 10.000 kayıtlık dengeli veri setinde `combined_text` kelime uzunluğu Fake sınıfında ortalama **439,42 kelime** (medyan: 391,0; min: 11; maks: 5.753), Real sınıfında ise ortalama **400,87 kelime** (medyan: 376,0; min: 35; maks: 3.210) olarak ölçülmüştür. İki sınıfın ortalama metin uzunluklarının birbirine yakın olması, modellerin salt belge uzunluğuna dayanarak yapay ayrım yapma riskini azaltmaktadır. Veri hazırlama sürecinin aşamaları Şekil 1'de görselleştirilmiştir.

![Şekil 1. ISOT Veri Seti Hazırlama Aşamalarında Sınıf Dağılımı ve Temizleme Özeti](figures/sekil_01_veri_hazirlama_dagilimi.png)

*Şekil 1. ISOT Veri Seti Hazırlama Aşamalarında Sınıf Dağılımı (Sol) ve Elenen Kayıtların Dağılımı (Sağ)*

---

## 6. Kullanılan Yöntemler

### 6.1. TF-IDF (Term Frequency – Inverse Document Frequency)

Metin belgelerinin makine öğrenmesi algoritmaları tarafından işlenebilmesi için her haber belgesi sabit boyutlu sayısal bir özellik vektörüne dönüştürülmüştür. `scikit-learn` kütüphanesindeki `TfidfVectorizer` (Pedregosa vd., 2011) kullanılarak bir belgedeki $t$ teriminin ağırlığı iki bileşenin çarpımıyla hesaplanmıştır (Spärck Jones, 1972; Salton & Buckley, 1988; Manning vd., 2008):

1. **Logaritmik Terim Frekansı (`sublinear_tf = True`):** Uzun haber metinlerinde aynı kelimenin onlarca kez geçmesinin ağırlığı doğrusal olarak şişirmesini önlemek amacıyla $tf(t, d) > 0$ için alt-doğrusal ölçekleme uygulanmıştır (Rennie vd., 2003):
   $$\text{wf}(t, d) = 1 + \ln(tf(t, d))$$
2. **Düzgünleştirilmiş Ters Belge Frekansı (*Smoothed IDF*):** Yalnızca $N_{\text{train}} = 8.000$ eğitim belgesi üzerinden $df_{\text{train}}(t)$ terimi içeren eğitim belgesi sayısını göstermek üzere sıfıra bölmeyi engelleyen standart `scikit-learn` formülü kullanılmıştır:
   $$\text{idf}(t) = \ln\left(\frac{1 + N_{\text{train}}}{1 + df_{\text{train}}(t)}\right) + 1$$

Elde edilen ham $\text{tfidf}(t, d) = \text{wf}(t, d) \cdot \text{idf}(t)$ vektörleri belge uzunluğu farklarını dengelemek amacıyla L2 normuna ($\|\mathbf{x}\|_2 = 1$) göre satır bazında normalize edilmiştir.

### 6.2. Unigram ve Bigram Temsili

Yalnızca tekil kelimelerden (*unigram*) oluşan temsiller kelime bağlamını kaybedebildiğinden `ngram_range = (1, 2)` yapılandırmasıyla hem tekil kelimeler hem de ardışık iki kelimelik diziler (*bigram*) özellik uzayına dahil edilmiştir. Örneğin `"white"` ve `"house"` tekil kelimelerinin yanı sıra `"white house"` veya `"breaking news"` gibi iki kelimelik kalıplar ayrı birer öznitelik olarak temsil edilmektedir. Bellek ve hesaplama verimliliğini korumak üzere eğitim korpusundaki terim frekansına göre en sık görülen `max_features = 100.000` terim seçilmiştir. Gerçekleşen eğitim sözlüğünde bu 100.000 özelliğin **20.096'sı unigram (%20,10)**, **79.904'ü ise bigram (%79,90)** terimlerinden oluşmuştur.

### 6.3. Multinomial Naive Bayes

İlk sınıflandırma modeli olarak yüksek boyutlu metin sınıflandırmada standart olasılıksal referans kabul edilen **Multinomial Naive Bayes** (`sklearn.naive_bayes.MultinomialNB`) kullanılmıştır (McCallum & Nigam, 1998). Bayes teoremine ve terimlerin sınıf etiketi verildiğinde koşullu bağımsız olduğu varsayımına dayanan model, bir $\mathbf{x}$ özellik vektörü için log-sonsal (*log-posterior*) skoru en yüksek sınıfı seçer:

$$\hat{y} = \arg\max_{c \in \{0, 1\}} \left[ \ln P(y = c) + \sum_{j=1}^{V} x_j \ln \hat{\theta}_{cj} \right], \quad \hat{\theta}_{cj} = \frac{\sum_{i: y_i = c} x_{ij} + \alpha}{\sum_{k=1}^{V} \sum_{i: y_i = c} x_{ik} + \alpha V}$$

Deneylerde varsayılan yapılandırma (`alpha = 1.0` Laplace düzgünleştirmesi, `fit_prior = True`) korunmuştur. Model parametreleri tek geçişli kapalı form toplamlarıyla hesaplandığından eğitim maliyeti son derece düşüktür; ancak unigram ve bigramların birlikte kullanıldığı uzayda koşullu bağımsızlık varsayımı ilişkili terimleri (örneğin bir bigram ile onu oluşturan unigramları) birbirinden bağımsız kanıtlar gibi toplama eğilimi taşır (Rennie vd., 2003).

### 6.4. Logistic Regression

İkinci sınıflandırma modeli olarak terimler arası koşullu bağımsızlık varsayımı yapmayan ayrımcı (*discriminative*) doğrusal sınıflandırıcı **Logistic Regression** (`sklearn.linear_model.LogisticRegression`) kullanılmıştır (Jurafsky & Martin, 2025). Model, bir haberin Fake (`y = 1`) sınıfına ait olma olasılığını lojistik sigmoid fonksiyonu üzerinden tahmin eder:

$$P(y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1 + \exp(-(\mathbf{w}^\top \mathbf{x} + b))}$$

Model ağırlıkları $\mathbf{w}$ ve sabit terim $b$, L2 düzenlileştirmeli (*regularization*, $C = 1,0$) ikili çapraz entropi kaybını minimize edecek biçimde `solver = "liblinear"` (Fan vd., 2008), `max_iter = 1000` ve `random_state = 42` parametreleriyle eğitilmiştir. Tüm ağırlıkların eşzamanlı optimize edilmesi, birbiriyle örtüşen unigram ve bigram özniteliklerinin aşırı ağırlık kazanmasını L2 cezasıyla frenlemektedir. Burada önemle belirtilmelidir ki modelin ürettiği $P(y = 1 \mid \mathbf{x})$ değerleri, eğitim dağılımına göre hesaplanan **model güven skorlarıdır**; bir haberin dış dünyadaki nesnel doğruluk veya yanlışlık olasılığı olarak yorumlanmamalıdır.

---

## 7. Deneysel Kurulum ve Değerlendirme Metrikleri

### 7.1. Katmanlı Eğitim/Test Ayrımı ve Veri Sızıntısının Önlenmesi

Deneysel süreç `src/train.py` ve `src/evaluate.py` olmak üzere birbirinden bağımsız çalıştırılabilen iki modül hâlinde yapılandırılmıştır (Şekil 2). İlk adımda `data/processed/balanced_dataset_10000.csv` dosyasının SHA-256 özeti, toplam kayıt sayısı (10.000), sınıf dengesi (5.000 Fake / 5.000 Real) ve boş `combined_text` bulunmadığı otomatik olarak doğrulanmıştır. Ardından veri seti katmanlı örnekleme (`stratify=label`, `random_state=42`) ile ayrılmıştır:

- **Eğitim Kümesi (%80):** 8.000 kayıt — 4.000 Fake (`label = 1`) ve 4.000 Real (`label = 0`)
- **Test Kümesi (%20):** 2.000 kayıt — 1.000 Fake (`label = 1`) ve 1.000 Real (`label = 0`)

![Şekil 2. Veri Sızıntısını Önleyen Uçtan Uca Sahte Haber Tespiti İş Akışı](figures/sekil_02_proje_is_akisi.png)

*Şekil 2. Veri Sızıntısını Önleyen Uçtan Uca Sahte Haber Tespiti İş Akışı*

Veri sızıntısını kesin olarak engellemek amacıyla şu protokol uygulanmıştır:
1. Eğitim ve test satır indeksleri ayrım anında kaydedilmiş ve iki kümenin kesişiminin boş olduğu doğrulanmıştır.
2. `src/train.py` betiği yalnızca 8.000 eğitim metnini alarak `vectorizer.fit_transform(X_train_text)` işlemini çalıştırmış; test metinlerine eğitim aşamasında hiç erişilmemiştir.
3. Eğitim sonunda oluşturulan 100.000 terimli sözlüğün kriptografik SHA-256 özeti kaydedilmiş, `src/evaluate.py` aşamasında yüklenen vektörleştiricinin sözlük özetinin değişmediği doğrulandıktan sonra 2.000 test metnine yalnızca `vectorizer.transform(X_test_text)` uygulanmıştır.
4. Test kümesi hiçbir hiperparametre seçimi, özellik eleme veya eşik ayarlama işleminde kullanılmamıştır.

Elde edilen `(8000, 100000)` boyutlu eğitim TF-IDF matrisi 3.391.746 sıfır olmayan hücre (%0,4240 yoğunluk), `(2000, 100000)` boyutlu test TF-IDF matrisi ise 853.036 sıfır olmayan hücre (%0,4265 yoğunluk) içermektedir. Deneysel kurulum parametreleri Tablo 3'te özetlenmiştir.

**Tablo 3. Deneysel Kurulum, TF-IDF ve Model Yapılandırma Özeti**

| Bileşen | Yapılandırma / Parametreler | Gerçekleşen Çıktı / Gözlem |
| :--- | :--- | :--- |
| Girdi Veri Seti | `balanced_dataset_10000.csv` (`combined_text` -> `label`) | 10.000 kayıt (5.000 Fake [1], 5.000 Real [0]) |
| Eğitim / Test Ayrımı | `%80 / %20`, `stratify=True`, `random_state=42` | Eğitim: 8.000 (4.000/4.000) \| Test: 2.000 (1.000/1.000) |
| `TfidfVectorizer` | `ngram_range=(1, 2)`, `lowercase=True`, `max_features=100000`, `sublinear_tf=True` | 100.000 özellik (20.096 unigram + 79.904 bigram); yalnızca eğitimde *fit* |
| TF-IDF Matris Süreleri | Eğitim `fit_transform` / Test `transform` | Eğitim: `5,831817 s` \| Test: `0,878380 s` |
| Multinomial Naive Bayes | `MultinomialNB(alpha=1.0, fit_prior=True, class_prior=None)` | Kapalı form tek geçişli eğitim |
| Logistic Regression | `LogisticRegression(max_iter=1000, random_state=42, solver="liblinear")` | L2 düzenlileştirme (`C=1.0`); **5 iterasyonda** tam yakınsama |

### 7.2. Değerlendirme Metrikleri

Değerlendirmede **Fake (`label = 1`) pozitif sınıf**, **Real (`label = 0`) negatif sınıf** ve karmaşıklık matrisi (*Confusion Matrix*) satır/sütun sırası **`[Real (0), Fake (1)]`** olarak tanımlanmıştır:

- **True Negative (TN):** Gerçekte *Real* olup *Real* tahmin edilen haber sayısı.
- **False Positive (FP):** Gerçekte *Real* olup hatalı biçimde *Fake* tahmin edilen haber sayısı.
- **False Negative (FN):** Gerçekte *Fake* olup hatalı biçimde *Real* tahmin edilen haber sayısı.
- **True Positive (TP):** Gerçekte *Fake* olup *Fake* tahmin edilen haber sayısı.

Bu dört büyüklük üzerinden hesaplanan performans ölçütleri:

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}, \quad \text{Fake Precision} = \frac{TP}{TP + FP}$$

$$\text{Fake Recall} = \frac{TP}{TP + FN}, \quad \text{Fake F1-score} = \frac{2 \cdot \text{Fake Precision} \cdot \text{Fake Recall}}{\text{Fake Precision} + \text{Fake Recall}}$$

---

## 8. Deneysel Sonuçlar

Dokunulmamış 2.000 kayıtlık test kümesi (1.000 Real, 1.000 Fake) üzerinde her iki modelin ürettiği gerçek performans metrikleri ve çalışma süreleri Tablo 4'te, karmaşıklık matrisi dökümü ise Tablo 5'te sunulmuştur.

**Tablo 4. Test Kümesi (n = 2.000) Üzerinde Modellerin Performans ve Süre Sonuçları (Pozitif Sınıf: Fake = 1)**

| Model | Accuracy | Fake Precision | Fake Recall | Fake F1-score | Eğitim Süresi (s) | Tahmin Süresi (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multinomial Naive Bayes** | 0,9610 | 0,9564 | 0,9660 | 0,9612 | **0,013934** | 0,006700 |
| **Logistic Regression** | **0,9800** | **0,9810** | **0,9790** | **0,9800** | 0,380967 | **0,002689** |
| **Fark (LR − MNB)** | **+0,0190** | **+0,0245** | **+0,0130** | **+0,0188** | +0,367033 | -0,004011 |

*Not: Altı ondalık basamaklı tam JSON/CSV değerleri Multinomial Naive Bayes için Fake Precision = 0,956436 ve Fake F1 = 0,961194; Logistic Regression için Fake Precision = 0,980962 ve Fake F1 = 0,979980'dir.*

**Multinomial Naive Bayes** modeli 2.000 test haberinin 1.922'sini doğru sınıflandırarak **0,9610 Accuracy** ve **0,9612 Fake F1-score** değerlerine ulaşmıştır. Model, 1.000 Fake haberin 966'sını yakalayarak yüksek bir duyarlılık (**0,9660 Fake Recall**) sergilemiş, buna karşılık 44 gerçek haberi yanlışlıkla Fake olarak etiketlediği için kesinlik metriği **0,9564 Fake Precision** düzeyinde kalmıştır.

**Logistic Regression** modeli ise 2.000 test haberinin 1.960'ını doğru sınıflandırarak **0,9800 Accuracy**, **0,9810 Fake Precision**, **0,9790 Fake Recall** ve **0,9800 Fake F1-score** elde etmiştir. `liblinear` çözücüsü 1.000 iterasyon sınırının çok altında, yalnızca **5 iterasyonda** yakınsamıştır. İki modelin metrik ve hata karşılaştırması Şekil 3'te, karmaşıklık matrisleri ise Tablo 5 ve Şekil 4'te gösterilmiştir.

![Şekil 3. Test Kümesi Üzerinde Model Performans ve Hata Dağılımı Karşılaştırması](figures/sekil_03_model_performans_karsilastirmasi.png)

*Şekil 3. Test Kümesi Sınıflandırma Metrikleri (Sol) ve Toplam Test Hatası Dağılımı (Sağ)*

**Tablo 5. Test Kümesi Karmaşıklık Matrisi (Confusion Matrix) Karşılaştırması (Sıra: `[Real = 0, Fake = 1]`)**

| Model | Matris `[[TN, FP], [FN, TP]]` | TN (`Real -> Real`) | FP (`Real -> Fake`) | FN (`Fake -> Real`) | TP (`Fake -> Fake`) | Toplam Hata |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **Multinomial Naive Bayes** | `[[956, 44], [34, 966]]` | 956 (%47,80) | 44 (%2,20) | 34 (%1,70) | 966 (%48,30) | **78 (%3,90)** |
| **Logistic Regression** | `[[981, 19], [21, 979]]` | **981 (%49,05)** | **19 (%0,95)** | **21 (%1,05)** | **979 (%48,95)** | **40 (%2,00)** |

![Şekil 4. Multinomial Naive Bayes ve Logistic Regression Karmaşıklık Matrisleri](figures/sekil_04_karmasiklik_matrisleri.png)

*Şekil 4. Multinomial Naive Bayes (Sol) ve Logistic Regression (Sağ) Karmaşıklık Matrisleri (`[Real = 0, Fake = 1]`)*

---

## 9. Sonuçların Karşılaştırılması ve Tartışılması

Deneysel bulgular incelendiğinde iki model arasında hem tahmin doğruluğu hem de hata yapısı bakımından net bir örüntü görülmektedir:

1. **Tutarlı Başarım Üstünlüğü ve Hata Azalması:** Logistic Regression, Multinomial Naive Bayes modelini dört temel metriğin tamamında geride bırakmıştır (`Accuracy`: +1,90 yüzde puan; `Fake Precision`: +2,45 yüzde puan; `Fake Recall`: +1,30 yüzde puan; `Fake F1-score`: +1,88 yüzde puan). Toplam yanlış sınıflandırılan haber sayısı 78'den 40'a düşerek **%48,72 oranında hata azalması** sağlanmıştır.
2. **İlişkili Unigram ve Bigram Özelliklerinin Etkisi:** Çıkarılan 100.000 TF-IDF özelliğinin %79,90'ı (79.904 özellik) bigramlardan oluşmaktadır. Bir belgede belirli bir bigram geçtiğinde onu oluşturan iki unigram da zorunlu olarak aynı belgede yer alır. Multinomial Naive Bayes tüm özellikleri koşullu bağımsız kabul ettiği için örtüşen unigram ve bigram kanıtlarını çift saymakta; bu durum özellikle bazı politik ifadeler içeren gerçek haberlerin Fake sınıfına kaymasına (44 False Positive) yol açmaktadır (Rennie vd., 2003). Buna karşılık L2-düzenlileştirmeli Logistic Regression tüm öznitelik ağırlıklarını ortak bir kayıp fonksiyonu altında optimize ederek ilişkili terimlerin ağırlıklarını dengelemekte; böylece yanlış alarmları (FP) 44'ten 19'a (**-%56,82**), kaçırılan sahte haberleri (FN) ise 34'ten 21'e (**-%38,24**) indirmektedir. Simetrik hata dağılımı (19 FP vs. 21 FN), Logistic Regression karar sınırının her iki sınıf için de dengeli çalıştığını göstermektedir.
3. **Hesaplama Süresi ve Doğruluk Ödünleşimi:** Multinomial Naive Bayes yalnızca **0,013934 saniyede** eğitilerek Logistic Regression'a (0,380967 saniye) kıyasla yaklaşık **27,3 kat** daha hızlı eğitim tamamlamıştır. Ancak her iki modelin eğitim süresi de yarım saniyenin altında kaldığından ve uçtan uca süreyi asıl olarak TF-IDF vektörleştirme adımı (eğitimde 5,83 saniye, testte 0,88 saniye) belirlediğinden, pratik kullanımda Logistic Regression'ın 0,37 saniyelik ek eğitim maliyeti karşılığında hata oranını neredeyse yarıya indirmesi açıkça tercih edilir bir ödünleşim sunmaktadır. Tahmin aşamasında ise her iki model de tek bir seyrek matris-vektör çarpımıyla 2.000 haberi birkaç milisaniye içinde (`0,006700 s` ve `0,002689 s`) sınıflandırabilmektedir.
4. **ISOT Veri Setindeki Editoryal Üslup Etkisi:** Her iki modelin de %96–%98 bandında yüksek doğruluk üretmesi yorumlanırken ISOT derlemesinin kaynak yapısı göz önünde bulundurulmalıdır (Ahmed vd., 2017; Pérez-Rosas vd., 2018). `True.csv` makalelerinin Reuters haber ajansının standartlaştırılmış, resmi ve mahreçli dilinden; `Fake.csv` makalelerinin ise daha duygusal, yorum ağırlıklı blog metinlerinden gelmesi, doğrusal modellerin unigram ve bigramlar üzerinden kaynak/üslup ayrımını çok keskin biçimde yakalamasını sağlamaktadır.

---

## 10. Kısıtlar ve Gelecek Çalışmalar

### 10.1. Bilimsel Doğruluk Çerçevesi ve Çalışmanın Sınırlılıkları

Elde edilen yüksek test metriklerinin bilimsel açıdan doğru yorumlanması için çalışmanın sınırları açık biçimde vurgulanmalıdır:

- **Metin Sınıflandırma vs. Gerçek Zamanlı Doğruluk Kontrolü (*Fact-Checking*):** Bu proje, ISOT veri setindeki haber metinlerinden *Fake* ve *Real* sınıflarını istatistiksel kelime örüntülerine göre ayırt etmeyi öğrenen bir metin sınıflandırma çalışmasıdır. Geliştirilen modeller dış bilgi tabanlarına, birincil belgelere veya güncel kanıtlara başvuran bağımsız bir *fact-checking* sistemi değildir (Zhou & Zafarani, 2020).
- **Mutlak Doğruluk Kanıtı Olmama:** Modelin bir haberi *Real* veya *Fake* olarak sınıflandırması, söz konusu haberdeki iddiaların mutlak anlamda doğru ya da yanlış olduğunu kanıtlamaz; yalnızca metnin dilsel yapısının eğitimdeki hangi sınıfa daha çok benzediğini gösterir.
- **Kaynak, Yayıncı ve Editoryal Üslup Yanlılığı (*Publisher / Style Bias*):** ISOT veri setinde gerçek haberlerin tekil olarak Reuters kaynağından, sahte haberlerin ise farklı alternatif sitelerden derlenmiş olması nedeniyle modeller olgusal doğruluktan ziyade yayıncı üslubunu ve ajans yazım kalıplarını öğrenmeye açıktır.
- **Alanlar Arası ve Zamansal Genelleme Sınırı:** Deneyler ISOT veri setinden oluşturulan 10.000 kayıtlık dengeli kümenin %20 test bölmesi üzerinde yürütülmüştür. Farklı haber kuruluşları, Reuters üslubunu taklit eden yanıltıcı metinler, 2017 sonrası güncel olaylar ve eğitimde hiç görülmemiş konu başlıkları üzerindeki genelleme başarısı bu çalışmada ayrıca test edilmemiştir.
- **Model Güven Skorlarının Yorumu:** Logistic Regression veya Naive Bayes tarafından üretilebilecek olasılık/güven (*confidence*) değerleri, modelin karar sınırına olan istatistiksel güvenini yansıtır; bir haberin gerçek dünyada doğru olma olasılığı olarak yorumlanmamalıdır.
- **Sözcüksel Temsil Sınırı:** Unigram ve bigram TF-IDF temsili yerel kelime çiftlerini yakalasa da uzun menzilli anlamsal ilişkileri, ironiyi, bağlamsal çelişkileri ve eş anlamlı ifadeleri temsil edememektedir.

### 10.2. Gelecek Çalışmalar

Gelecek çalışmalarda dört somut geliştirme adımı önerilmektedir: (1) yayıncı üslubu etkisini ölçmek üzere ajans mahreç kalıpları temizlenmiş metinlerle ablasyon deneyi yapılması ve modellerin farklı kaynaklardan derlenmiş dış veri setleri (ör. FakeNewsNet veya çok alanlı derlemler; Shu vd., 2017; Pérez-Rosas vd., 2018) üzerinde çapraz kaynak (*cross-domain*) testine tabi tutulması; (2) Logistic Regression katsayıları üzerinden her iki sınıfı en çok belirleyen unigram/bigram özniteliklerinin hata örnekleriyle birlikte niteliksel olarak incelenmesi; (3) olasılık çıktılarının güvenilirliğini değerlendirmek üzere kalibrasyon analizi (Brier skoru ve güvenilirlik diyagramları) eklenmesi; (4) klasik TF-IDF taban çizgisinin bağlamsal dil modelleriyle aynı sızıntısız protokol altında karşılaştırılması.

---

## 11. Sonuç

Bu çalışmada ISOT Fake News Dataset kullanılarak sahte haber tespiti için uçtan uca tekrarlanabilir, yalın ve veri sızıntısından arındırılmış bir doğal dil işleme ve makine öğrenmesi hattı geliştirilmiştir. Ham 44.898 haber kaydından boş ve birebir kopya içeriklerin temizlenmesiyle 38.584 tekil makalelik temiz havuz elde edilmiş; `random_seed = 42` ile oluşturulan 10.000 kayıtlık dengeli veri seti (5.000 Fake, 5.000 Real) katmanlı %80/%20 ayrımıyla eğitim (8.000) ve test (2.000) kümelerine bölünmüştür. Yalnızca eğitim kümesi üzerinde kurulan 100.000 özellikli (20.096 unigram, 79.904 bigram) TF-IDF temsili üzerinde eğitilen iki klasik modelden **Multinomial Naive Bayes** 0,013934 saniyede **0,9610 Accuracy** ve **0,9612 Fake F1-score** üreterek çok hızlı ve güçlü bir referans noktası oluşturmuş; **Logistic Regression** ise 0,380967 saniyede (5 iterasyon) **0,9800 Accuracy**, **0,9810 Fake Precision**, **0,9790 Fake Recall** ve **0,9800 Fake F1-score** değerlerine ulaşarak toplam test hatasını 78'den 40'a düşürmüştür. Bulgular, doğru ön işleme ve sızıntısız unigram+bigram TF-IDF temsiliyle eşleştirilen L2-düzenlileştirmeli Logistic Regression modelinin aynı derlem içi haber sınıflandırmada yüksek doğruluk ve düşük hesaplama maliyeti sunduğunu; bununla birlikte gerçek dünya uygulamalarında yayıncı üslubu yanlılığı ve bağımsız kanıt doğrulama gereksiniminin mutlaka gözetilmesi gerektiğini ortaya koymaktadır.

---

## Kaynakça

1. Ahmed, H., Traore, I., & Saad, S. (2017). Detection of online fake news using N-gram analysis and machine learning techniques. *Intelligent, Secure, and Dependable Systems in Distributed and Cloud Environments (ISDDC 2017)*, Lecture Notes in Computer Science, 10618, 127–138. https://doi.org/10.1007/978-3-319-69155-8_9
2. Ahmed, H., Traore, I., & Saad, S. (2018). Detecting opinion spams and fake news using text classification. *Security and Privacy*, 1(1), e9. https://doi.org/10.1002/spy2.9
3. Fan, R.-E., Chang, K.-W., Hsieh, C.-J., Wang, X.-R., & Lin, C.-J. (2008). LIBLINEAR: A library for large linear classification. *Journal of Machine Learning Research*, 9, 1871–1874.
4. ISOT Research Lab. (2022). *Fake News Detection Datasets* [Veri seti]. University of Victoria, Information Security and Object Technology Research Lab. https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/
5. Jurafsky, D., & Martin, J. H. (2025). *Speech and Language Processing* (3rd ed. draft). Stanford University. https://web.stanford.edu/~jurafsky/slp3/
6. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. https://doi.org/10.1017/CBO9780511809071
7. McCallum, A., & Nigam, K. (1998). A comparison of event models for naive bayes text classification. *AAAI-98 Workshop on Learning for Text Categorization* (Technical Report WS-98-05), 41–48.
8. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
9. Pérez-Rosas, V., Kleinberg, B., Lefevre, A., & Mihalcea, R. (2018). Automatic detection of fake news. *Proceedings of the 27th International Conference on Computational Linguistics (COLING 2018)*, 3391–3401.
10. Rennie, J. D. M., Shih, L., Teevan, J., & Karger, D. R. (2003). Tackling the poor assumptions of naive bayes text classifiers. *Proceedings of the 20th International Conference on Machine Learning (ICML 2003)*, 616–623.
11. Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management*, 24(5), 513–523. https://doi.org/10.1016/0306-4573(88)90021-0
12. Shu, K., Sliva, A., Wang, S., Tang, J., & Liu, H. (2017). Fake news detection on social media: A data mining perspective. *ACM SIGKDD Explorations Newsletter*, 19(1), 22–36. https://doi.org/10.1145/3137597.3137600
13. Spärck Jones, K. (1972). A statistical interpretation of term specificity and its application in retrieval. *Journal of Documentation*, 28(1), 11–21. https://doi.org/10.1108/eb026526
14. Wang, W. Y. (2017). “Liar, liar pants on fire”: A new benchmark dataset for fake news detection. *Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, 422–426. https://doi.org/10.18653/v1/P17-2067
15. Zhou, X., & Zafarani, R. (2020). A survey of fake news: Fundamental theories, detection methods, and opportunities. *ACM Computing Surveys*, 53(5), Article 109. https://doi.org/10.1145/3395046
