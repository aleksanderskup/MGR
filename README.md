# Badanie skuteczności algorytmów uczenia głębokiego w kontroli wyposażenia pracowników w środki ochrony indywidualnej

> **Study on the effectiveness of deep learning algorithms in monitoring employee equipment with personal protective equipment**

[![Python](https://img.shields.io/badge/Python-3.11.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv10-00FFFF?logo=yolo&logoColor=black)](https://docs.ultralytics.com/)
[![CUDA](https://img.shields.io/badge/CUDA-12.7-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Label Studio](https://img.shields.io/badge/Label%20Studio-Adnotacje-FF6B6B)](https://labelstud.io/)

Praca dyplomowa magisterska obroniona na **Politechnice Lubelskiej** (Wydział Elektrotechniki i Informatyki, kierunek *Inżynierskie Zastosowania Informatyki w Elektrotechnice*, blok *Informatyka Przemysłowa*).

* **Autor:** Aleksander Skup
* **Promotor:** dr hab. inż. Zbigniew Omiotek, prof. uczelni
* **Rok:** Lublin, 2025
* **Pełna treść pracy:** [`PracaMagisterska_Skup_Aleksander.pdf`](./PracaMagisterska_Skup_Aleksander.pdf)

---

## Spis treści

1. [Cel i zakres badań](#cel-i-zakres-badań)
2. [Zbiór danych i adnotacje](#zbiór-danych-i-adnotacje)
3. [Metodologia i środowisko badawcze](#metodologia-i-środowisko-badawcze)
4. [Wyniki i porównanie modeli YOLOv10](#wyniki-i-porównanie-modeli-yolov10)
5. [Szczegółowa analiza najlepszego modelu — YOLOv10m](#szczegółowa-analiza-najlepszego-modelu--yolov10m)
6. [Testowanie na żywo i ograniczenia](#testowanie-na-żywo-i-ograniczenia)
7. [Proponowany system automatycznej kontroli ŚOI](#proponowany-system-automatycznej-kontroli-śoi)
8. [Struktura repozytorium](#struktura-repozytorium)
9. [Technologie](#technologie)

---

## Cel i zakres badań

Celem pracy była analiza porównawcza pięciu wariantów architektury **YOLOv10** (`n`, `s`, `m`, `l`, `x`) pod kątem automatycznej detekcji **braku środków ochrony indywidualnej (ŚOI)** u pracowników oraz wybór rozwiązania oferującego najlepszy kompromis między skutecznością wykrywania a pracą w czasie rzeczywistym.

W ramach pracy zrealizowano następujące etapy:
* opracowanie autorskiego zbioru danych łączącego zdjęcia osób w pełnym, częściowym oraz niekompletnym wyposażeniu BHP,
* adnotację obrazów w programie **Label Studio** w formacie YOLO,
* augmentację danych oraz trening pięciu modeli YOLOv10 z wykorzystaniem techniki **transfer learning**,
* ewaluację modeli za pomocą metryk precyzji, czułości, F1, `mAP50`, `mAP50-95`, czasu wnioskowania oraz FPS,
* testy wybranego modelu na obrazie wideo z kamery w czasie rzeczywistym,
* opracowanie koncepcji systemu automatycznej kontroli ŚOI na placach budowy z wykorzystaniem autonomicznych dronów.

---

## Zbiór danych i adnotacje

### Koncepcja klas

W przeciwieństwie do typowych prac wykrywających obecność odzieży ochronnej, w badaniu przyjęto podejście polegające na bezpośrednim wykrywaniu **braku** wymaganych elementów wyposażenia. Za kompletny zestaw ŚOI przyjęto: **kask**, **okulary ochronne**, **rękawice** oraz **kamizelkę odblaskową**.

| Klasa | Opis |
| :--- | :--- |
| `no_helmet` | Brak kasku ochronnego na głowie pracownika |
| `no_glasses` | Brak okularów ochronnych |
| `no_vest` | Brak kamizelki odblaskowej |
| `no_gloves` | Brak rękawiczek ochronnych na dłoniach |

> **Uwaga:** Ze względu na ograniczoną dostępność zdjęć ze specjalistycznym sprzętem BHP, w procesie etykietowania każdy rodzaj okularów i rękawiczek traktowano jako spełniający wymagania ochronne.

### Charakterystyka zbioru

Zbiór powstał z połączenia fotografii z serwisów stockowych (m.in. Shutterstock, iStockphoto) oraz wybranych przykładów ze zbioru **People Clothing Segmentation**. Dane podzielono w proporcji **75% : 25%** na zbiór treningowy i walidacyjny (zrezygnowano z osobnego zbioru testowego ze względu na ograniczoną liczbę zdjęć).

<img width="623" height="272" alt="Przykładowe zdjęcia wykorzystane w badaniach" src="https://github.com/user-attachments/assets/84052de3-1026-4f3e-b5e4-43dc3d705c13" />

| Statystyka | Zbiór treningowy (75%) | Zbiór walidacyjny (25%) |
| :--- | :---: | :---: |
| **Liczba wszystkich zdjęć** | 2036 | 679 |
| **Liczba zdjęć tła (bez obiektów)** | 436 | 154 |
| Obiekty `no_gloves` | 3623 *(1421 zdjęć)* | 1207 *(472 zdjęcia)* |
| Obiekty `no_glasses` | 1865 *(1275 zdjęć)* | 605 *(407 zdjęć)* |
| Obiekty `no_vest` | 2420 *(1462 zdjęcia)* | 816 *(481 zdjęć)* |
| Obiekty `no_helmet` | 2287 *(1389 zdjęć)* | 760 *(449 zdjęć)* |

<img width="732" height="462" alt="Statystyka i rozkład zbioru danych" src="https://github.com/user-attachments/assets/95b66c55-2d56-43c0-807e-0afd166f8fac" />

### Augmentacja danych

Aby zwiększyć różnorodność danych treningowych i zdolność uogólniania modeli, obrazy poddawano w każdej iteracji losowej augmentacji:
* regulacja barwy: `[-0.015, 0.015]`
* regulacja nasycenia: `[-0.7, 0.7]`
* regulacja jasności: `[-0.4, 0.4]`
* przesunięcie obrazu: `[-0.1, 0.1]`
* przeskalowanie obrazu: `[-0.5, 0.5]`
* odbicie lustrzane: `[-0.5, 0.5]`
* mozaika łącząca 4 obrazy w jeden

### Oznaczanie obrazów w Label Studio

Adnotacje wykonano w programie **Label Studio**, eksportując ramki ograniczające w znormalizowanym formacie YOLO (`nr_klasy x_środka y_środka szerokość wysokość`).

<img width="624" height="220" alt="Proces oznaczania obrazów w Label Studio" src="https://github.com/user-attachments/assets/6cc9ae6b-ca8e-4fad-81bf-591e8aae3434" />

#### Obejście limitu 100 zdjęć w projekcie Label Studio

Label Studio domyślnie ogranicza import pojedynczego projektu do 100 plików. Limit ten ominięto, generując listę ścieżek (`List of tasks`) za pomocą poniższego skryptu PowerShell oraz ustawiając zmienne środowiskowe `LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true` i `LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT`:

```powershell
$RELATIVE_PATH = "f:\\PRACA_MAGISTERSKA\\IMAGES_TO_LABEL"
$DATASET_DIR = "IMAGES_TO_LABEL"
$OUTPUT_FILENAME = "paths.txt"

# Find all files in the dataset folder and format paths for Label Studio
Get-ChildItem -Path "$RELATIVE_PATH" -File |
    ForEach-Object {"/data/local-files/?d=$DATASET_DIR/$($_.Name)"} |
    Set-Content -Path "$OUTPUT_FILENAME"
```

<img width="1566" height="176" alt="Import wielu obrazów w Label Studio" src="https://github.com/user-attachments/assets/183049f7-7622-49a9-ade7-35bdaf065d11" />

---

## Metodologia i środowisko badawcze

### Konfiguracja treningu
* **Architektura:** YOLOv10 (`n`, `s`, `m`, `l`, `x`) — warianty NMS-free z mechanizmem *dual label assignments* oraz modułami `SCDown`, `C2fCIB` i `PSA`.
* **Transfer learning:** modele wstępnie wytrenowane na zbiorze COCO (`640×640 px`) z zamrożeniem pierwszych warstw (`freeze=10`).
* **Ewaluacja:** próg `IoU = 0.6`.
* **Kryterium wyboru najlepszego modelu (`Fit`):**

$$\text{Fit} = 0{,}1 \cdot \text{mAP50} + 0{,}9 \cdot \text{mAP50-95}$$

### Stanowisko sprzętowo-programowe

| Komponent | Specyfikacja |
| :--- | :--- |
| **CPU** | Intel Core i5-8400 |
| **GPU** | NVIDIA GeForce RTX 3060 12 GB VRAM |
| **RAM** | 24 GB |
| **System operacyjny** | Windows 11 Pro 24H2 |
| **Środowisko ML** | Python 3.11.11, CUDA 12.7, PyTorch 2.5.1, Ultralytics 8.3.82 |

---

## Wyniki i porównanie modeli YOLOv10

### Zestawienie ogólne wszystkich wariantów

| Model | Najlepsza epoka | Próg pewności | Precyzja [%] | Czułość [%] | mAP50 [%] | mAP50-95 [%] | F1 [%] | Czas wnioskowania [ms] | Prędkość wideo [FPS] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv10n** | 117 | 0,334 | 92,7 | 88,6 | 94,7 | 61,0 | 90,5 | **3,37** | **84,75** |
| **YOLOv10s** | 130 | 0,380 | 93,9 | 89,2 | 95,2 | 61,6 | 91,4 | 4,88 | 71,45 |
| **YOLOv10m** :trophy: | 110 | 0,364 | 93,9 | **91,7** | 96,4 | **63,8** | 92,7 | 10,29 | 53,30 |
| **YOLOv10l** | 100 | 0,431 | 94,2 | 91,6 | 96,1 | 63,4 | **92,8** | 15,90 | 43,70 |
| **YOLOv10x** | 70 | 0,350 | **94,3** | 91,4 | **96,7** | 63,4 | 92,7 | 25,67 | 31,76 |

### Szczegółowe wyniki zwycięskiego modelu — YOLOv10m

Model **YOLOv10m** okazał się rozwiązaniem optymalnym do kontroli ŚOI w czasie rzeczywistym: osiągnął **najwyższą czułość (91,7%)**, **najwyższe `mAP50-95` (63,8%)** oraz najwyższy współczynnik dopasowania (`Fit = 67,1%`), utrzymując przy tym płynne przetwarzanie obrazu z prędkością **53,30 FPS** (czas wnioskowania `10,29 ms`).

| Klasa | Precyzja [%] | Czułość [%] | mAP50 [%] | mAP50-95 [%] | F1 [%] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `all` | **93,9** | **91,7** | **96,4** | **63,8** | **92,7** |
| `no_glasses` | 93,7 | 89,4 | 96,2 | 58,1 | 91,4 |
| `no_gloves` | 92,1 | 89,1 | 93,5 | 60,4 | 90,5 |
| `no_helmet` | 93,9 | 94,6 | 97,8 | 63,5 | 94,2 |
| `no_vest` | 95,9 | 93,8 | 98,2 | 73,1 | 94,8 |

> W zadaniach wymagających maksymalnej przepustowości na słabszym sprzęcie dobrą alternatywą jest **YOLOv10s** (71,45 FPS).

### Wykresy porównawcze

<p align="center">
  <img width="490" height="299" alt="Porównanie precyzji" src="https://github.com/user-attachments/assets/57b8d278-624d-4d7d-8b7b-94580da885ca" />
  <img width="494" height="297" alt="Porównanie czułości" src="https://github.com/user-attachments/assets/92a40e19-e706-49f1-a3e0-666b46202dee" />
  <img width="490" height="298" alt="Porównanie F1" src="https://github.com/user-attachments/assets/4ab6a3d0-dd42-4dac-bba8-ffb40c1dbe2c" />
  <img width="497" height="301" alt="Porównanie mAP50" src="https://github.com/user-attachments/assets/9126a9c3-7192-4607-82ac-5db55f24c35d" />
  <img width="495" height="300" alt="Porównanie mAP50-95" src="https://github.com/user-attachments/assets/369af649-9d2c-4145-ba5a-94580da885ca" />
  <img width="497" height="301" alt="Porównanie czasu wnioskowania" src="https://github.com/user-attachments/assets/1a6594d0-726e-4a3c-a5a6-37735b741323" />
  <img width="497" height="301" alt="Porównanie FPS" src="https://github.com/user-attachments/assets/6b40f313-e767-4935-baf9-881f881f8fac" />
</p>

---

## Szczegółowa analiza najlepszego modelu — YOLOv10m

### Parametry techniczne i przebieg treningu (`dataset-v2-finetune-1`)

Najlepszy przebieg treningowy dla wariantu `YOLOv10m` (oznaczony w repozytorium jako [`yolov10m/runs/detect/dataset-v2-finetune-1`](./yolov10m/runs/detect/dataset-v2-finetune-1)) osiągnął optymalny punkt w **epoce nr 110** (`epoch110.pt`, czas treningu do tej epoki: `6593,37 s`, ok. 1 h 50 min).

| Parametr | Wartość |
| :--- | :--- |
| **Złożoność (trening)** | `288` warstw, `16 576 768` parametrów, `64,5 GFLOPs` |
| **Złożoność (po fuzji / inferencja)** | `159` warstw, `16 455 016` parametrów, `63,4 GFLOPs` |
| **Optymalizator (`auto`)** | `AdamW` (`lr0 = 0,00125`, `momentum = 0,9`, `warmup_epochs = 3,0`) |
| **Regularyzacja i trening** | `freeze = 10`, `patience = 50`, `batch = -1` (AutoBatch), `amp = True`, `close_mosaic = 10` |
| **Straty w epoce 110 (`results.csv`)** | `train/box_loss = 1,919`, `val/box_loss = 2,488`, `train/cls_loss = 0,856`, `val/cls_loss = 0,957` |

<p align="center">
  <img width="48%" alt="YOLOv10m Box Loss" src="./zdjecia_YOLOv10m/YOLOv10m_model_3_box_loss.png" />
  <img width="48%" alt="YOLOv10m Cls Loss" src="./zdjecia_YOLOv10m/YOLOv10m_model_3_cls_loss.png" />
  <br/>
  <img width="70%" alt="YOLOv10m Metryki treningu" src="./zdjecia_YOLOv10m/YOLOv10m_model_3_metrics.png" />
</p>

### Walidacja przy zaostrzonym progu IoU (`IoU = 0.7`, `conf = 0.364`)

Poza standardową ewaluacją przy `IoU = 0.6` ([`val9`](./yolov10m/runs/detect/val9)), w notatniku [`yolov10m.ipynb`](./yolov10m.ipynb) przeprowadzono również dodatkową walidację przy wyższym progu dopasowania ramek (`IoU = 0.7`, `conf = 0.364`, zapisaną w [`val7`](./yolov10m/runs/detect/val7)):

| Klasa | Precyzja [%] | Czułość [%] | mAP50 [%] | mAP50-95 [%] | F1 [%] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `all` | **94,4** | **91,3** | **94,6** | **65,3** | **92,8** |
| `no_glasses` | 94,5 | 88,8 | 93,7 | 59,6 | 91,6 |
| `no_gloves` | 92,6 | 88,7 | 91,7 | 62,5 | 90,6 |
| `no_helmet` | 94,2 | 94,3 | 96,5 | 65,5 | 94,3 |
| `no_vest` | 96,3 | 93,5 | 96,3 | 73,5 | 94,9 |

### Macierz pomyłek i krzywe jakości (`val9`, `IoU = 0.6`)

Na macierzy pomyłek (`679` zdjęć walidacyjnych, `3388` obiektów) model osiągnął **0 pomyłek między klasami** (`no_glasses`: `554` TP, `no_gloves`: `1095` TP, `no_helmet`: `727` TP, `no_vest`: `770` TP) — wszystkie błędne klasyfikacje dotyczyły wyłącznie relacji obiekt–tło (`263` fałszywych detekcji oraz `242` pominięć, głównie dla klasy `no_gloves`).

<p align="center">
  <img width="32%" alt="Macierz pomyłek YOLOv10m" src="./yolov10m/runs/detect/val9/confusion_matrix.png" />
  <img width="32%" alt="Krzywa F1-Confidence YOLOv10m" src="./yolov10m/runs/detect/val9/F1_curve.png" />
  <img width="32%" alt="Krzywa Precision-Recall YOLOv10m" src="./yolov10m/runs/detect/val9/PR_curve.png" />
</p>

### Przykładowe predykcje modelu

#### Predykcje z etykietami klas i pewnością ([`yolov10m/predictions/`](./yolov10m/predictions))

<p align="center">
  <img width="32%" alt="Predykcja result_1" src="./yolov10m/predictions/result_1.jpg" />
  <img width="32%" alt="Predykcja result_2" src="./yolov10m/predictions/result_2.jpg" />
  <img width="32%" alt="Predykcja result_3" src="./yolov10m/predictions/result_3.jpg" />
</p>

#### Predykcje z progiem `conf = 0.364` ([`yolov10m/runs/detect/predict11/`](./yolov10m/runs/detect/predict11))

* **Pełne wyposażenie ŚOI** (lewy obrazek — brak fałszywych alarmów dla kasku, okularów i kamizelki),
* **Częściowy brak ŚOI** (środkowy obrazek — wykryty brak okularów i rękawiczek przy obecności kasku i kamizelki),
* **Scena z placu budowy** (prawy obrazek — wykrycie braku kamizelek oraz częściowego braku rękawiczek).

<p align="center">
  <img width="32%" alt="Pełny zestaw ŚOI - brak detekcji naruszeń" src="./yolov10m/runs/detect/predict11/stock-photo-engineers-railway-survey-wearing-safety-uniform-under-conversation-document-and-tablet-on-hand-2468533629.jpg" />
  <img width="32%" alt="Brak okularów i rękawiczek przy kasku i kamizelce" src="./yolov10m/runs/detect/predict11/stock-photo-latin-woman-with-curly-hair-wearing-a-hard-hat-and-reflective-vest-stands-confidently-in-a-city-2576103397.jpg" />
  <img width="32%" alt="Plac budowy - wykrywanie braków ŚOI" src="./yolov10m/runs/detect/predict11/stock-photo-pouring-cement-or-concrete-with-a-concrete-mixer-truck-construction-site-with-a-reinforced-2143145861.jpg" />
</p>

---

## Testowanie na żywo i ograniczenia

Model **YOLOv10m** przetestowano w detekcji na żywo z wykorzystaniem kamery telefonu Xiaomi 12 (`640×480 @ 30 FPS` oraz `2560×1440 @ 30 FPS`).

**Najważniejsze obserwacje:**
* **Kamizelki i kaski (`no_vest`, `no_helmet`):** wykrywane stabilnie nawet z odległości **10 metrów** od obiektywu.
* **Okulary (`no_glasses`):** poprawna detekcja do ok. **3 metrów** — na większych dystansach obiekt zajmuje zbyt małą część kadru.
* **Rękawiczki (`no_gloves`):** najtrudniejsza klasa we wszystkich modelach — zdarzają się fałszywe detekcje na tle oraz pominięcia w sytuacji, gdy pracownikowi brakuje wyłącznie rękawiczek do pełnego kompletu ŚOI.
* **Warunki pracy:** model zachowuje stabilność przy zmiennym oświetleniu (także o zmierzchu) oraz różnych rozdzielczościach wejściowych; włączenie śledzenia obiektów ogranicza migotanie detekcji kosztem spadku wydajności o ok. 10 FPS przy źródle 30 FPS.
* **Dalszy rozwój:** przed wdrożeniem produkcyjnym konieczne jest rozszerzenie zbioru o zdjęcia wyłącznie certyfikowanego sprzętu BHP, przykłady małych obiektów w mikroskali (np. okulary/dłonie z dużej odległości), materiały o niższej jakości niż 1080p oraz pracowników w zróżnicowanych pozach.

---

## Proponowany system automatycznej kontroli ŚOI

Na podstawie wyników badań zaproponowano architekturę systemu monitoringu bezpieczeństwa dla placów budowy i terenów otwartych, łączącą wizję komputerową, robotykę oraz komunikację bezprzewodową:

* **Flota autonomicznych dronów** (min. 6 jednostek klasy DJI Matrice latających parami dla zachowania ciągłości pracy podczas ładowania),
* **Przetwarzanie brzegowe (Edge AI):** jednostka **NVIDIA Jetson Orin** (`200 TOPS`, `60 W`) na pokładzie drona uruchamiająca model **YOLOv10m** w czasie rzeczywistym,
* **Nawigacja i optyka:** precyzyjne pozycjonowanie **RTK-GNSS** (dokładność ok. `2 cm`) oraz kamery HD z zoomem optycznym,
* **Inteligentne zarządzanie (RL):** planowanie trasy i omijanie przeszkód za pomocą algorytmu **DDPG**, a także przydział dronów, obszarów nadzoru i kolejkowanie ładowania na podstawie rozlokowania pracowników,
* **Komunikacja i alertowanie:** sieć **Wi-Fi 6 Mesh** (zasięg ~500 m na nadajnik) oraz **LoRaWAN** (zasięg do 15 km) przesyłające natychmiastowe alerty do centrum kontroli i pracowników.

```mermaid
flowchart TD
    A["Inicjalizacja floty dronów (RTK-GNSS, Jetson Orin)"] --> B["Autonomiczne skanowanie terenu (RL / DDPG)"]
    B --> C{"Czy wykryto pracownika?"}
    C -- Nie --> F["Kontrola stanu baterii"]
    C -- Tak --> D["Detekcja ŚOI przez YOLOv10m"]
    D --> E{"Zgodność z wymogami ŚOI?"}
    E -- Tak --> F
    E -- Nie --> G["Alert do Centrum Kontroli i pracownika (Wi-Fi 6 Mesh / LoRaWAN)"]
    G --> F
    F -- Poziom wysoki --> B
    F -- Poziom niski --> H["Powrót do stacji ładowania"]
```

---

## Struktura repozytorium

| Plik / Katalog | Opis |
| :--- | :--- |
| [`PracaMagisterska_Skup_Aleksander.pdf`](./PracaMagisterska_Skup_Aleksander.pdf) | Pełny tekst pracy dyplomowej magisterskiej |
| [`yolov10n.ipynb`](./yolov10n.ipynb) | Trening, walidacja i predykcja modelu **YOLOv10n** |
| [`yolov10s.ipynb`](./yolov10s.ipynb) | Trening, walidacja i predykcja modelu **YOLOv10s** |
| [`yolov10m.ipynb`](./yolov10m.ipynb) | Trening, walidacja i predykcja wybranego modelu **YOLOv10m** |
| [`yolov10l.ipynb`](./yolov10l.ipynb) | Trening, walidacja i predykcja modelu **YOLOv10l** |
| [`yolov10x.ipynb`](./yolov10x.ipynb) | Trening, walidacja i predykcja modelu **YOLOv10x** |
| [`WYKRESY.ipynb`](./WYKRESY.ipynb) | Generowanie wykresów strat, metryk treningowych oraz tabel porównawczych |
| [`Summary.ipynb`](./Summary.ipynb) | Zbiorcze uruchamianie TensorBoard dla wszystkich wariantów YOLOv10 |
| [`yolov10m/`](./yolov10m) | Konfiguracja (`data.yaml`), logi treningowe (`dataset-v2-finetune-1`), walidacje (`val9`, `val7`) oraz przykładowe predykcje (`predictions/`, `predict11/`) najlepszego modelu |
| [`zdjecia_YOLOv10m/`](./zdjecia_YOLOv10m) | Wygenerowane wykresy strat (`box_loss`, `cls_loss`) i metryk walidacji dla 5 przebiegów treningu YOLOv10m |
| [`.gitignore`](./.gitignore) | Wykluczenie ciężkich wag modeli (`*.pt`, `*.torchscript`), plików wideo (`*.avi`), logów TensorBoard i pośrednich przebiegów |
| [`README.md`](./README.md) | Dokumentacja projektu |

---

## Technologie

* **Deep Learning & Computer Vision:** Python 3.11, PyTorch 2.5.1, Ultralytics (YOLOv10), CUDA 12.7
* **Przygotowanie danych:** Label Studio, PowerShell
* **Analiza i wizualizacja:** Pandas, NumPy, Matplotlib, Seaborn, Jupyter Notebook, TensorBoard
