# OpenCV Playground Day 1

Day 1 icin hazirlanan bu seri, OpenCV'nin temel goruntu isleme kavramlarini interaktif notebook'lar uzerinden denemek icin tasarlandi.

## Kaggle Notebook Linkleri

- NB00: <https://www.kaggle.com/code/oaslananka/opencv-playground-00-pixel-numpy>
- NB01: <https://www.kaggle.com/code/oaslananka/opencv-playground-01-image-color-blur>
- NB02: <https://www.kaggle.com/code/oaslananka/opencv-playground-02-roi-hsv-morphology>
- NB03: <https://www.kaggle.com/code/oaslananka/opencv-playground-03-edges-contours>

## Bu Seride Ne Var?

### `opencv-playground-00-pixel-numpy.ipynb`

Kaggle:
<https://www.kaggle.com/code/oaslananka/opencv-playground-00-pixel-numpy>

Odak:

- goruntunun NumPy dizisi olarak okunmasi
- piksel, kanal, `shape`, `dtype`
- temel alpha / beta mantigi

Bu notebook ile:

- tek tek piksel degerlerini inceleyebilirsin
- kanal mantigini gorebilirsin
- kendi gorselinde temel piksel davranisini test edebilirsin

### `opencv-playground-01-image-color-blur.ipynb`

Kaggle:
<https://www.kaggle.com/code/oaslananka/opencv-playground-01-image-color-blur>

Odak:

- BGR vs RGB
- renk uzaylari
- blur
- parlaklik / kontrast

Bu notebook ile:

- farkli renk donusumlerini deneyebilirsin
- blur parametrelerini degistirip detay kaybini gorebilirsin
- kontrast arttirma tekniklerini karsilastirabilirsin

### `opencv-playground-02-roi-hsv-morphology.ipynb`

Kaggle:
<https://www.kaggle.com/code/oaslananka/opencv-playground-02-roi-hsv-morphology>

Odak:

- ROI secimi
- HSV ile renk filtreleme
- morfoloji ile maske temizleme

Bu notebook ile:

- ilgilendigin bolgeyi ayirabilirsin
- belirli bir rengi maskeyle secip filtreleyebilirsin
- maske kalitesinin parametrelerle nasil degistigini gorebilirsin

### `opencv-playground-03-edges-contours.ipynb`

Kaggle:
<https://www.kaggle.com/code/oaslananka/opencv-playground-03-edges-contours>

Odak:

- edge detection
- contour analizi
- basit olcumler

Bu notebook ile:

- kenar tespit yontemlerini karsilastirabilirsin
- contour mantigini deneyebilirsin
- nesne siniri, alan ve kutu gibi temel ciktilari gorebilirsin

## Nasil Kullanilir?

En dogal kullanim sekli Kaggle uzerindendir:

1. Notebook'u ac
2. Hazir gorsellerden birini sec veya kendi gorselini yukle
3. Parametreleri degistir
4. Girdi ve ciktiyi ayni anda karsilastir
5. Hangi parametrenin neyi degistirdigini gozlemle

Bu repo, "aynı kavram kendi gorselimde de calisiyor mu?" sorusuna hizli cevap vermek icin hazirlandi.

## Ekran Goruntuleri

`screenshots/` klasorunde public tanitim icin kullanilabilecek gercek notebook ekran goruntuleri bulunur:

## Örnek Görsel

![Varsayilan demo gorseli](assets/uretim_hatti.jpg)

- [Pixel and Numpy ekran goruntusu](screenshots/opencv-playground-00-pixel-numpy.png)

  ![Pixel and Numpy notebook ekran goruntusu](screenshots/opencv-playground-00-pixel-numpy.png)

- [Image, Color and Blur ekran goruntusu](screenshots/opencv-playground-01-image-color-blur.png)

  ![Image, Color and Blur notebook ekran goruntusu](screenshots/opencv-playground-01-image-color-blur.png)

- [ROI, HSV and Morphology ekran goruntusu](screenshots/opencv-playground-02-roi-hsv-morphology.png)

  ![ROI, HSV and Morphology notebook ekran goruntusu](screenshots/opencv-playground-02-roi-hsv-morphology.png)

- [Edges and Contours ekran goruntusu](screenshots/opencv-playground-03-edges-contours.png)

  ![Edges and Contours notebook ekran goruntusu](screenshots/opencv-playground-03-edges-contours.png)

## Repo Yapisi

- `assets/` klasoru repo icinde tutulan varsayilan gorselleri barindirir.
- Kok dizindeki `.ipynb` dosyalari ana calisma kopyalaridir.
- `opencv_playground_shared.py` ortak yardimci moduldur.
- `nb00/`, `nb01/`, `nb02/`, `nb03/` klasorleri Kaggle notebook push klasorleridir.
- `shared-dataset/` klasoru ortak Python dosyasinin Kaggle dataset olarak yayinlandigi klasordur.
