# SIGK – projekt 4: Kompresja siatek 3D – dokumentacja

## 1. Zadanie i dane

Celem jest sieć neuronowa (PyTorch) do kompresji siatek 3D, czyli zmniejszenia
liczby wierzchołków, krawędzi i ścian. Redukcję do ~10% ścian wykonuje skrypt
`decimate_mesh` z instrukcji (QEM, *Quadric Error Metrics*). Wyniki porównujemy
z oryginałem za pomocą trzech metryk: stopnia kompresji, odległości Chamfera
i kątowego RMSE.

**Dane:** [ModelNet10_small](https://huggingface.co/datasets/MichielBontenbal/ModelNet10_small),
10 klas × 5 modeli CAD (`.off`). Zgodnie z instrukcją **trening na 4 pierwszych
modelach** (wg numeru) każdej klasy (40 siatek), a **test na ostatnim** (10 siatek):
`bathtub_0154, bed_0610, chair_0984, desk_0255, dresser_0278, monitor_0557,
night_stand_0276, sofa_0778, table_0490, toilet_0393`.

Do doboru hiperparametrów (ablacje, rozdz. 7) używamy podziału *dev*: trening na
3 pierwszych modelach każdej klasy, walidacja na 4. Zbiór testowy nie bierze
udziału w żadnej decyzji projektowej.

Siatki są małe i „CADowe”: od 112 do 34 052 ścian po czyszczeniu, z wieloma
składowymi spójnymi, cienkimi elementami (blaty, ścianki), niespójną orientacją
ścian i powierzchniami otwartymi (tylko 1 z 50 siatek jest wodoszczelna).

## 2. Punkt wyjścia: QEM z instrukcji

`meshnet/mesh_ops.py` zawiera skrypt `decimate_mesh` w niezmienionej postaci, z
jednym dodatkiem: parametrem `return_transform`, który zwraca użytą normalizację
(środek i skalę bounding boxa). **Uwaga z instrukcji:** oryginał trzeba
znormalizować tak samo jak siatkę zdecymowaną. Robimy to *dokładnie tą samą*
transformacją, a nie osobną normalizacją oryginału po jego własnym bounding
boxie, bo QEM nieco zmienia bounding box i obie siatki byłyby wtedy lekko
przesunięte względem siebie. Oryginał jest też czyszczony tak samo jak w kroku 1
skryptu (scalanie wierzchołków, usuwanie duplikatów i zdegenerowanych ścian),
co nie zmienia jego powierzchni.

`scripts/prepare_data.py` dla każdej siatki zapisuje:
- `orig.off`: znormalizowany oryginał,
- `dec_0.100.off`: wynik `decimate_mesh(ratio=0.10)`, czyli **baseline**,
- `dec_<r>.off` dla r ∈ {2,5; 5; 7,5; 15; 20}%: dodatkowe stopnie decymacji, w tym
  samym układzie współrzędnych. Służą do augmentacji treningu i krzywej
  rate–distortion,
- `samples.npz`: 100 000 punktów równomiernie próbkowanych na oryginale
  (z normalnymi ścian).

### Obserwacje dotyczące QEM (`fast_simplification` w trimesh)

1. **Decymacja często nie osiąga zadanej liczby ścian.** Dla wielu siatek QEM
   zatrzymuje się na „podłodze”: niezależnie od celu zostaje tyle samo ścian,
   np. bathtub_0154: 865 → 625 (72%, a nie 10%), chair_0984: 488 → 387,
   table_0490: 983 → 557. Algorytm nie zwija krawędzi brzegowych ani tych,
   które odwróciłyby ściany, a siatki CAD składają się głównie z takich krawędzi.
   Stopień kompresji przy „10%” waha się więc od 1,05 do 13.

   ![decimation_floor](figures/decimation_floor.png)

2. **QEM usuwa całe małe składowe spójne.** table_0490 ma 27 składowych w
   oryginale i 15 po QEM: zniknęły **nogi stołu** (zostały tylko ściany blatu),
   desk_0255: 4 → 2, sofa_0778: 53 → 24. Tego nie da się naprawić przesuwaniem
   wierzchołków (rozdz. 6.3).

3. Tam, gdzie QEM działa, jego wierzchołki leżą *na* powierzchni oryginału
   (zwijanie krawędzi do punktu minimalizującego kwadrykę). Błąd bierze się więc
   z **fragmentów oryginału, których nic nie pokrywa** (spłaszczone detale, ścięte
   narożniki), a nie z niedokładnego położenia wierzchołków.

## 3. Metryki

Wszystkie metryki liczymy względem znormalizowanego oryginału (`meshnet/mesh_ops.py:all_metrics`).

- **Stopień kompresji** = rozmiar pliku oryginału / rozmiar pliku skompresowanego.
  Oba pliki zapisujemy w formacie zbioru (`.off`) tym samym eksporterem i z tą
  samą precyzją (10 cyfr po przecinku), więc stosunek odzwierciedla wyłącznie
  redukcję geometrii. Pliki z datasetu mają różną precyzję zapisu i
  nieznormalizowaną skalę, więc porównanie z nimi mieszałoby dwa efekty.
  Wpływ precyzji zapisu badamy osobno (rozdz. 8.2).
- **Odległość Chamfera** (symetryczna, punkt–powierzchnia):
  `CD = mean_a d(a, B) + mean_b d(b, A)`. Po 20 000 punktów na każdej powierzchni,
  a odległość do *powierzchni* drugiej siatki liczona jest dokładnie
  (`trimesh.proximity.closest_point`). Wariant punkt–chmura ma „podłogę”
  wynikającą z gęstości próbkowania, ten nie: idealna siatka ma CD ≈ 0. Jednostki
  to układ znormalizowany, krawędź bounding boxa = 2. W CSV jest też CD² i
  odległość Hausdorffa.
- **Kątowe RMSE:** funkcja `compute_normal_error` z instrukcji. Jedyna zmiana to
  stałe ziarno losowania (`seed`), żeby wyniki były powtarzalne.

### Na co uważać przy kątowym RMSE

Metryka porównuje normalną oryginału w punkcie z normalną *najbliższej ściany*
siatki skompresowanej, **ze znakiem**. Na tych danych dominują w niej przypadki
~180°, a nie drobne odchylenia:

| siatka (QEM 10%) | kąt > 150° | 30–150° | < 10° | kątowe RMSE |
|---|---|---|---|---|
| bathtub_0114 | 19,1% | 21,3% | 32,7% | 83,3° |
| desk_0255 | 28,9% | 13,9% | 55,6% | 101,5° |
| bed_0610 | 2,9% | 7,4% | 81,9% | 36,6° |

Źródła odwróceń: cienkie elementy (płyta z dwiema przeciwległymi ścianami)
zwinięte przez QEM do jednej powierzchni, gdzie połowa próbek „widzi” ścianę
o przeciwnej normalnej, oraz niespójna orientacja ścian w oryginałach. Nawet
**oryginał porównany sam ze sobą** daje dla dresser_0278 RMSE = 37,8°
(nakładające się ściany o przeciwnych normalnych). Sprawdziliśmy też korektę
wyroczni, czyli odwrócenie ścian, których normalna nie zgadza się z większością
przypisanych próbek. Poprawia ona średnie RMSE tylko o 1,4° (46,2° → 44,8°), więc
nie jest to droga do poprawy. Wniosek: kątowe RMSE na tym zbiorze mierzy głównie
topologię (czy obie strony cienkich elementów przetrwały), a ruch wierzchołków
ma na nie ograniczony wpływ.

## 4. Metoda: MeshRefineNet

**Idea:** QEM wyznacza topologię (które wierzchołki i ściany zostają), a sieć
**przesuwa wierzchołki** tak, by siatka lepiej pokrywała oryginał. Liczba
wierzchołków i ścian, a więc rozmiar pliku, się nie zmienia, a jakość przy tym
samym rozmiarze rośnie. Daje to też lepszą kompresję przy tej samej jakości:
mocniejsza decymacja + sieć zamiast słabszej decymacji (rozdz. 8.1).

Sieć działa **po stronie kodera**: przy kompresji mamy oryginał, więc sieć może
z niego korzystać. Dekoder dostaje tylko wynikowy plik `.off`, bez żadnych
dodatkowych danych. Dla porównania trenujemy też wariant „tylko dekoder”, bez
dostępu do oryginału (`--no-context`).

```mermaid
flowchart LR
    A[oryginał] -->|decimate_mesh 10%| B[siatka QEM]
    A -->|8192 ze 100k próbek| C[próbki oryginału]
    B --> D["cechy wierzchołków<br/>(pozycja, normalna, długość krawędzi)"]
    C --> E["residua: próbka → najbliższa ściana<br/>(uśrednione na wierzchołkach ściany)"]
    C --> F["PointNet: k=32 najbliższych próbek"]
    D & E & F --> G["6 × EdgeConv<br/>na krawędziach siatki"]
    G --> H["Δx = c₁·r + c₂·(r·n)n + c₃·r̄_sąsiedzi"]
    H -->|"× T=3 iteracje (wspólne wagi)"| B
    H --> I[siatka skompresowana .off]
```

Szczegóły (`meshnet/models.py`):

- **Cechy residuów** (`geometry.residual_features`). Każdą próbkę oryginału
  przypisujemy do najbliższej ściany bieżącej siatki i liczymy wektor residuum
  r = próbka − najbliższy punkt ściany. Wektory, ich długości i zgodność
  normalnych uśredniamy na 3 wierzchołkach tej ściany. Wierzchołek dowiaduje się
  w ten sposób, **która część oryginału nie jest pokryta i gdzie leży**. To ten
  sam sygnał, który stoi za gradientem odległości Chamfera.
- Kontekst oryginału to 8192 losowe próbki (ze 100 000), z których liczone są
  residua i kontekst lokalny.
- **Kontekst lokalny:** PointNet na k=32 najbliższych próbkach oryginału
  (pozycje względne w jednostkach lokalnej długości krawędzi, normalne).
- **GNN:** 6 bloków EdgeConv z residualnym połączeniem i LayerNorm. Wiadomości
  wzdłuż krawędzi siatki, agregacja mean + max. Szerokość 128, 0,8 M parametrów.
- **Głowica = wyuczony krok optymalizatora:** dla każdego wierzchołka sieć
  przewiduje 3 współczynniki c₁..c₃ dla wektorów: własne residuum r, jego
  składowa normalna (r·n)n i średnie residuum sąsiadów. Wszystkie te wektory
  znikają, gdy oryginał jest już pokryty, więc **siatka, którą QEM zrobił
  idealnie, zostaje nietknięta**. Ostatnia warstwa jest inicjalizowana zerami:
  nienauczona sieć to identyczność (= QEM).
- **Iteracje:** krok powtarzamy T=3 razy z tymi samymi wagami, za każdym razem
  licząc residua i kontekst w nowych pozycjach.

### Funkcja straty (`meshnet/losses.py`)

Strata odwzorowuje metryki ewaluacyjne, ale jest różniczkowalna i zaimplementowana
w czystym PyTorch (bez pytorch3d), w tym dokładna odległość punkt–trójkąt:

```
L = log(CD) + w_n · log(1 − cos) + w_lap · L_lap + w_flip · L_flip
```

- **CD:** oryginał → siatka (dokładna odległość 2048 losowych próbek oryginału do
  powierzchni siatki) plus siatka → oryginał (2048 punktów różniczkowalnie
  próbkowanych na siatce, dokładna odległość do *powierzchni* oryginału),
- **1 − cos:** normalna oryginału vs normalna *najbliższej ściany* siatki, ze
  znakiem. Dokładnie to, co mierzy kątowe RMSE,
- **L_lap:** zmiana laplasjanu względem siatki QEM (zachowanie lokalnego kształtu),
  **L_flip:** kara za ściany, których normalna obróciła się o > 90° (fałdy),
- **logarytm** sprawia, że strata nie zależy od skali błędu: każda siatka wnosi
  swoją *względną* poprawę. Bez niego gradient zdominowałyby siatki z ogromnym
  błędem, a „psucie” siatek, które QEM zrobił dobrze, prawie nic by nie
  kosztowało (rozdz. 5).

Argmin najbliższej ściany liczymy bez autograd, a odległość z gradientem tylko
dla wybranej ściany, więc pamięć jest O(n) zamiast O(n·m).

### Trening (`scripts/train.py`)

- Każdy przykład to losowa siatka treningowa × losowy stopień decymacji
  (2,5–20%, łącznie 237 par siatka × stopień). Uczy to sieć różnych „poziomów zniszczenia”.
- Augmentacja: losowy obrót wokół osi pionowej, odbicie lustrzane (z odwróceniem
  kolejności wierzchołków ścian) i anizotropowe skalowanie 0,85–1,15.
- AdamW, lr 3·10⁻⁴, warmup 200 kroków + cosine decay, 4000 kroków po 2 siatki,
  gradient clipping 1,0. Nadzór wszystkich T iteracji z wagami 0,25 / 0,5 / 1.
- Bierzemy model z **ostatniego kroku**: na zbiorze testowym niczego nie
  wybieramy.
- Punkt odniesienia bez sieci: **optymalizacja per-siatka**, czyli Adam
  bezpośrednio na pozycjach wierzchołków jednej siatki z tą samą stratą,
  300 kroków (`compress.optimize_direct`).

## 5. Przebieg projektowania: co nie działało i dlaczego

Ta część dokumentuje eksperymenty, które doprowadziły do opisanej architektury.

1. **Pierwsza wersja: tylko PointNet na k najbliższych próbkach + swobodna
   głowica Δx.** Sieć nie poprawiała **nawet siatek treningowych**. Po kilkuset
   krokach wracała do identyczności (stosunek CD sieć/QEM ≈ 1,00). Diagnoza:
   - prosta reguła bez sieci, `x ← x + α·r̄` (10 iteracji), dawała CD × 0,75,
     więc sygnał w residuach jest,
   - gradient straty względem pozycji jest zgodny z kierunkiem residuów
     (cos = 0,72) i stabilny między losowaniami próbek (cos = 0,78),
   - model **z jednym parametrem** α uczył się bez problemu (CD × 0,82 na walidacji),
   - natomiast pełna sieć musiała sama „odkryć”, że przesunięcie ma być
     proporcjonalne do residuum, a przy szumie gradientu od jednej siatki na krok
     zostawała przy identyczności.

   Wierzchołki QEM leżą już na powierzchni oryginału (obserwacja 3 z rozdz. 2),
   więc najbliższe próbki wokół wierzchołka nie mówią, *co jest niepokryte*.
   **Rozwiązanie:** cechy residuów + głowica w postaci kroku wzdłuż residuów
   (wyuczony optymalizator). Po tej zmianie sieć zaczęła się uczyć: val CD
   × 0,75 po 800 krokach w szybkim teście (1 siatka na krok, bez augmentacji).
2. **Podłoga próbkowania w stracie.** Składnik siatka → oryginał liczony
   początkowo do *chmury* 4096 próbek miał szum ~0,02. Na siatkach, które QEM
   odtworzył idealnie (bathtub_0154, dresser_0278: CD = 0,0001), sieć zaczynała je
   „trząść” (CD 0,0033, kątowe RMSE 4,8° → 17°). **Rozwiązanie:** dokładna
   odległość do powierzchni oryginału, przesunięcia tylko wzdłuż residuów (zerowe
   dla pokrytych fragmentów) i strata logarytmiczna. Po zmianie te siatki
   zostają z CD = 0,0001.
3. **Konflikt Chamfer ↔ kątowe RMSE.** Bezpośrednia optymalizacja samego CD
   zmniejsza go 1,5–4×, ale kątowe RMSE zwykle rośnie. Dla cienkiej płyty
   zwiniętej do jednej ściany optimum Chamfera to płaszczyzna środkowa, a wtedy
   połowa próbek trafia na stronę z przeciwną normalną (wzrost w paśmie
   150–180°). Strata normalnych liczona po najbliższym *punkcie* zamiast
   najbliższej *ścianie* tego nie widziała, więc zamieniliśmy ją na dokładną
   wersję. Kompromis reguluje waga `w_n` (rozdz. 7).

## 6. Wyniki na zbiorze testowym (10 siatek, 10%)

Warianty:
- **decimate_mesh 10%:** skrypt z instrukcji (baseline),
- **sieć:** QEM + MeshRefineNet (surowe wyjście po 3 iteracjach),
- **sieć + weryfikacja:** to samo, ale koder, który ma oryginał, liczy stratę
  (dokładne CD + normalne, stałe próbki) dla siatki QEM i po każdej iteracji
  sieci, a następnie zapisuje najlepszą z nich. To typowa dla kompresji kontrola
  jakości po stronie kodera: sieć proponuje, koder weryfikuje. Wynik nigdy nie
  jest gorszy od QEM (w sensie straty), a koszt to ~1 s na siatkę,
- **optymalizacja:** punkt odniesienia bez sieci, 300 kroków Adama na
  wierzchołkach każdej siatki z tą samą stratą.

Wszystkie warianty mają tę samą topologię co QEM, więc stopień kompresji jest
identyczny. Różnice rzędu 0,01 wynikają z innej długości zapisu liczb w `.off`.

### 6.1. Tabela z instrukcji

| Siatka | St. kompresji | Chamfer | Kątowe RMSE [°] |
|---|---|---|---|
| bathtub_0154 (decimate_mesh 10%) | 1,33 | 0,0001 | 4,75 |
| bathtub_0154 (sieć) | 1,33 | 0,0001 | 4,29 |
| bathtub_0154 (sieć + weryfikacja) | 1,33 | 0,0001 | 4,39 |
| bathtub_0154 (optymalizacja) | 1,33 | 0,0004 | 26,90 |
| bed_0610 (decimate_mesh 10%) | 6,11 | 0,0112 | 36,55 |
| bed_0610 (sieć) | 6,11 | 0,0116 | 37,76 |
| bed_0610 (sieć + weryfikacja) | 6,11 | 0,0112 | 36,55 |
| bed_0610 (optymalizacja) | 6,11 | 0,0057 | 32,95 |
| chair_0984 (decimate_mesh 10%) | 1,29 | 0,0085 | 27,21 |
| chair_0984 (sieć) | 1,29 | 0,0101 | 28,67 |
| chair_0984 (sieć + weryfikacja) | 1,29 | 0,0085 | 27,22 |
| chair_0984 (optymalizacja) | 1,29 | 0,0035 | 28,75 |
| desk_0255 (decimate_mesh 10%) | 1,71 | 0,0947 | 101,49 |
| desk_0255 (sieć) | 1,71 | 0,0932 | 106,93 |
| desk_0255 (sieć + weryfikacja) | 1,71 | 0,0947 | 101,49 |
| desk_0255 (optymalizacja) | 1,72 | 0,0098 | 89,96 |
| dresser_0278 (decimate_mesh 10%) | 7,13 | 0,0001 | 40,47 |
| dresser_0278 (sieć) | 7,13 | 0,0001 | 43,73 |
| dresser_0278 (sieć + weryfikacja) | 7,13 | 0,0001 | 44,83 |
| dresser_0278 (optymalizacja) | 7,13 | 0,0005 | 45,15 |
| monitor_0557 (decimate_mesh 10%) | 11,34 | 0,0356 | 42,33 |
| monitor_0557 (sieć) | 11,33 | 0,0330 | 43,64 |
| monitor_0557 (sieć + weryfikacja) | 11,34 | 0,0327 | 42,90 |
| monitor_0557 (optymalizacja) | 11,32 | 0,0158 | 28,74 |
| night_stand_0276 (decimate_mesh 10%) | 10,73 | 0,0049 | 23,74 |
| night_stand_0276 (sieć) | 10,73 | 0,0037 | 25,36 |
| night_stand_0276 (sieć + weryfikacja) | 10,73 | 0,0037 | 25,11 |
| night_stand_0276 (optymalizacja) | 10,73 | 0,0014 | 28,46 |
| sofa_0778 (decimate_mesh 10%) | 10,67 | 0,0185 | 80,31 |
| sofa_0778 (sieć) | 10,67 | 0,0174 | 90,85 |
| sofa_0778 (sieć + weryfikacja) | 10,67 | 0,0178 | 84,17 |
| sofa_0778 (optymalizacja) | 10,66 | 0,0090 | 88,95 |
| table_0490 (decimate_mesh 10%) | 1,85 | 0,0584 | 51,58 |
| table_0490 (sieć) | 1,85 | 0,1030 | 58,72 |
| table_0490 (sieć + weryfikacja) | 1,85 | 0,0584 | 51,77 |
| table_0490 (optymalizacja) | 1,85 | 0,0387 | 65,12 |
| toilet_0393 (decimate_mesh 10%) | 8,82 | 0,1500 | 64,56 |
| toilet_0393 (sieć) | 8,82 | 0,1027 | 61,61 |
| toilet_0393 (sieć + weryfikacja) | 8,82 | 0,1026 | 61,53 |
| toilet_0393 (optymalizacja) | 8,82 | 0,0656 | 55,17 |
| | | | |
| **średnia (decimate_mesh 10%)** | 6,10 | 0,0382 | 47,30 |
| **średnia (sieć)** | 6,10 | 0,0375 | 50,16 |
| **średnia (sieć + weryfikacja)** | 6,10 | 0,0330 | 48,00 |
| **średnia (optymalizacja)** | 6,10 | 0,0150 | 49,01 |

### 6.2. Podsumowanie

| metoda | Chamfer (średnia) | Chamfer (mediana) | sieć/QEM (śr. geom.) | CD² | Hausdorff | kątowe RMSE | lepiej / gorzej niż QEM (CD) | czas / siatkę |
|---|---|---|---|---|---|---|---|---|
| decimate_mesh 10% | 0,0382 | 0,0149 | 1,000 | 0,0085 | 0,289 | 47,3° | – | 0,05 s |
| sieć | 0,0375 | 0,0145 | 0,975 | **0,0066** | **0,253** | 50,2° | 6 / 3 | 0,4 s |
| sieć + weryfikacja | **0,0330** | 0,0145 | 0,908 | 0,0074 | 0,282 | 48,0° | 4 / **0** | 1,0 s |
| optymalizacja per-siatka | 0,0150 | 0,0074 | 0,642 | 0,0016 | 0,173 | 49,0° | 8 / 2 | 34 s |

Obserwacje:
- **Sieć + weryfikacja zmniejsza średnią odległość Chamfera o 14%** przy tym
  samym rozmiarze pliku, a kątowe RMSE pozostaje praktycznie bez zmian
  (+0,7°). Na żadnej siatce testowej wynik nie jest gorszy od QEM.
- Największe zyski są tam, gdzie QEM mocno zniekształcił kształt:
  toilet_0393 (0,150 → 0,103, a kątowe RMSE 64,6° → 61,5°), night_stand_0276
  (0,0049 → 0,0037, −24%), monitor_0557 (−8%), sofa_0778 (−4%).
- **Siatki, które QEM zrobił idealnie** (bathtub_0154, dresser_0278: CD = 0,0001),
  zostają nietknięte. To efekt konstrukcji głowicy (ruch tylko wzdłuż residuów)
  i straty logarytmicznej (rozdz. 5).
- **Porażka surowej sieci: table_0490** (0,058 → 0,103). QEM usunął nogi stołu,
  a sieć ściąga wierzchołki blatu w ich stronę i powstają duże fałszywe ściany
  („kurtyny”). Brakujące nogi są wtedy bliżej siatki (błąd oryginał → siatka
  0,071 → 0,013, rys. `error_maps`), ale fałszywe ściany są daleko od oryginału.
  Weryfikacja wykrywa to i zostawia QEM.
- Surowa sieć ma najlepsze CD² i Hausdorffa (redukuje największe błędy), ale
  kątowe RMSE rośnie o 2,9°. Opisany w rozdz. 3 konflikt sprawia, że przesunięcie
  ścianki zwiniętej płyty poprawia CD, a psuje kąty.
- Optymalizacja per-siatka jest ~2,5× lepsza w CD, ale trwa **~100× dłużej**
  (34 s vs 0,4 s na siatkę) i też nie poprawia kątowego RMSE. Sieć to
  „zamortyzowana” wersja tej optymalizacji: jeden przebieg zamiast 300 kroków.
- Wynik na teście (CD × 0,91–0,975) jest słabszy niż na walidacji (× 0,745,
  rozdz. 7). Połowa siatek testowych jest po QEM już prawie idealna albo ma
  błąd wynikający z usuniętych składowych, którego przesuwanie wierzchołków nie
  naprawi.

Uwaga: operacje `index_add_` / `scatter_reduce` na GPU są niedeterministyczne, więc powtórne
uruchomienie ewaluacji może dać różnice w 4. cyfrze znaczącej.

### 6.3. Wizualizacje

Kolumny: oryginał, QEM 10%, QEM + sieć, QEM + sieć + weryfikacja, optymalizacja
per-siatka. Krawędzie siatek skompresowanych są narysowane, a w tytułach podana
jest liczba ścian, CD i kątowe RMSE.

![comparison_a](figures/comparison_a.png)
![comparison_b](figures/comparison_b.png)

**Mapy błędu:** powierzchnia *oryginału* pokolorowana odległością od siatki
skompresowanej (ciemniej = większy błąd; skala wspólna w wierszu). Widać, które
części oryginału giną po kompresji i jak sieć je „dociąga” (np. nogi
table_0490, zbiornik toalety toilet_0393). Uwaga: ta mapa pokazuje tylko kierunek
oryginał → siatka. Fałszywe ściany sieci (table_0490) widać na
`comparison_b.png` i w metryce CD.

![error_maps](figures/error_maps.png)

![metrics_per_mesh](figures/metrics_per_mesh.png)

**Demo** (`just predict data/raw/toilet/toilet_0393.off`): pojedyncza siatka
przechodzi przez cały pipeline (decymacja, sieć, weryfikacja) i dostaje metryki,
mapy błędu oraz interaktywny podgląd 3D w HTML (`results/demo/*_viewer.html`):

![demo](figures/demo_toilet_0393.png)

## 7. Ablacje (zbiór walidacyjny)

Trening na 3 pierwszych modelach każdej klasy, walidacja na 4. modelu (10 siatek
nieużywanych w treningu). 1000 kroków na wariant. Metryki trimesh jak w
rozdz. 6, przy 10% ścian:

| wariant | Chamfer | sieć/QEM (śr. geom.) | Hausdorff | kątowe RMSE | lepiej niż QEM (CD) |
|---|---|---|---|---|---|
| decimate_mesh 10% | 0,0857 | 1,000 | 0,326 | 60,5° | – |
| **sieć (bazowa: T=3, w_n=0,3)** | **0,0552** | **0,745** | **0,224** | 64,1° | 9/10 |
| 1 iteracja (T=1) | 0,0618 | 0,813 | 0,260 | 63,4° | 9/10 |
| bez dostępu do oryginału (tylko dekoder) | 0,0857 | 1,000 | 0,326 | 60,6° | 5/10 |
| w_n = 0 (bez składnika normalnych) | 0,0555 | 0,743 | 0,228 | 64,1° | 9/10 |
| w_n = 1 | 0,0565 | 0,753 | 0,232 | 64,5° | 9/10 |
| optymalizacja per-siatka (bez sieci) | 0,0293 | 0,299 | 0,197 | 52,9° | 10/10 |

![ablations](figures/ablations.png)

Wnioski:
- **Dostęp do oryginału jest kluczowy.** Sieć „tylko dekoder”, która widzi
  wyłącznie siatkę QEM, nic nie poprawia (× 1,000) i uczy się identyczności.
  Siatka QEM nie zawiera informacji o tym, co zostało usunięte. To wspiera
  projekt „po stronie kodera”.
- **Iteracje pomagają:** 3 kroki z tymi samymi wagami dają × 0,745 zamiast
  × 0,813. Więcej iteracji tylko w teście (T=5, T=8 bez douczania) daje już
  marginalny zysk (CD 0,0552 → 0,0536 → 0,0530) kosztem kątów (64,1° → 64,6°).
  Zostajemy przy T=3.
- **Waga składnika normalnych ma niewielki wpływ** (w_n ∈ {0; 0,3; 1}: CD w
  zakresie ±2%, kąty ±0,5°). Sieć nie uczy się obracać ścian, bo jej baza ruchu
  składa się z residuów *pozycji*.
- **Próba: gradient składnika normalnych jako 4. wektor bazowy**
  (*learned gradient descent*, opcja `--grad-basis`). Trening był niestabilny:
  po 750 krokach val CD = 0,83 (× 1,32 względem QEM). Gradient ma moduł ~1/długość
  krawędzi i dla małych ścian eksploduje. Wariant odrzucony, kod zostawiony jako
  opcja.

## 8. Dodatkowe eksperymenty

### 8.1. Rate–distortion (stopnie decymacji 2,5–20%)

Ta sama sieć (trenowana na wszystkich stopniach) zastosowana do każdego stopnia
decymacji siatek testowych (`results/rate_distortion.csv`). Średnie po 10
siatkach:

| docelowy % ścian | śr. liczba ścian | stopień kompresji | CD: QEM | CD: + sieć | CD: + sieć + weryf. | kąt. RMSE: QEM | + sieć + weryf. |
|---|---|---|---|---|---|---|---|
| 2,5% | 967 | 6,83 | 0,0635 | 0,0546 | **0,0502** | 49,7° | 50,0° |
| 5% | 967 | 6,83 | 0,0635 | 0,0548 | **0,0502** | 49,7° | 50,0° |
| 7,5% | 967 | 6,81 | 0,0635 | 0,0545 | **0,0503** | 49,7° | 49,8° |
| 10% | 999 | 6,10 | 0,0380 | 0,0374 | **0,0330** | 47,3° | 48,4° |
| 15% | 1088 | 4,86 | 0,0277 | 0,0293 | **0,0250** | 40,9° | 41,8° |
| 20% | 1346 | 3,92 | 0,0190 | 0,0231 | **0,0186** | 35,8° | 36,1° |

![rate_distortion](figures/rate_distortion.png)
![rate_distortion_mean](figures/rate_distortion_mean.png)

- Weryfikowana sieć **obniża krzywą rate–distortion na każdym stopniu**
  (−2% do −21% CD), przy praktycznie tym samym kątowym RMSE. Największy zysk
  jest przy najmocniejszej decymacji, gdzie QEM gubi najwięcej.
- Surowa sieć przy 15–20% pogarsza średnią. Tam QEM jest już dobry, a „kurtyny”
  na kilku siatkach (table_0490) dominują średnią. Weryfikacja to eliminuje.
- Zysk nie wystarcza, żeby „przeskoczyć” na mocniejszą decymację przy tej samej
  jakości. Na żadnej siatce testowej sieć przy wyższym stopniu kompresji nie
  dorównuje QEM przy niższym (sprawdzone dla wszystkich par punktów). Sieć
  poprawia więc jakość przy danym rozmiarze, a nie zmniejsza rozmiaru przy
  danej jakości.
- Dla 4 z 10 siatek testowych krzywa QEM to jeden punkt (podłoga decymacji z
  rozdz. 2: bathtub_0154, chair_0984, desk_0255, table_0490), a dla bed_0610 i
  dresser_0278 to tylko 2 punkty.

### 8.2. Precyzja zapisu współrzędnych

Plik `.off` to tekst, a trimesh zapisuje domyślnie 10 cyfr po przecinku. W
układzie [-1, 1]³ 4 cyfry oznaczają błąd kwantyzacji ≤ 5·10⁻⁵, czyli o dwa rzędy
wielkości mniej niż typowe CD. Siatkę wczytujemy z powrotem z zapisanych bajtów,
więc metryki uwzględniają kwantyzację (`results/quantization.csv`):

| cyfry po przecinku | st. kompresji | CD: QEM | CD: QEM + sieć + weryf. |
|---|---|---|---|
| 10 (domyślnie) | 6,10 | 0,03820 | 0,03294 |
| 6 | 7,52 | 0,03820 | 0,03294 |
| 5 | 7,99 | 0,03820 | 0,03294 |
| **4** | **8,52** | 0,03823 | **0,03296** |
| 3 | 9,13 | 0,03850 | 0,03320 |

![quantization](figures/quantization.png)

Zapis z 4 cyframi zwiększa stopień kompresji o **40%** (6,10 → 8,52) bez
mierzalnej zmiany jakości. W połączeniu z siecią daje to wariant lepszy od
baseline'u w obu wymiarach naraz: **kompresja 8,52 vs 6,10 i CD 0,0330 vs
0,0382**. Przy małych siatkach rozmiar pliku zależy w dużej części od listy
ścian (indeksy), której precyzja nie dotyczy, dlatego zysk maleje przy 3 cyfrach.

## 9. Wnioski

1. **Skrypt QEM z instrukcji ma na tych danych dwie poważne wady:** często nie
   osiąga 10% ścian (stopień kompresji 1,3–13 zamiast ~10) i usuwa całe małe
   składowe (nogi stołu). Wierzchołki, które zostają, leżą na oryginale, więc
   błąd pochodzi z niepokrytych fragmentów.
2. **MeshRefineNet** (GNN po stronie kodera, cechy residuów, krok wzdłuż
   residuów, 3 iteracje) zmniejsza odległość Chamfera przy **tym samym rozmiarze
   pliku**: o 26% na walidacji (śr. geom.) i o 14% na teście (z weryfikacją
   kodera). Siatek, które QEM zrobił dobrze, nie zmienia, a przetwarzanie trwa
   0,4 s na siatkę (z weryfikacją ~1 s).
3. **Informacja o oryginale jest konieczna.** Wariant tylko-dekoder nie poprawia
   niczego. To argument za umieszczeniem sieci w koderze.
4. **Kątowe RMSE jest trudne do poprawy przesuwaniem wierzchołków.** Dominują w
   nim odwrócone normalne cienkich elementów zwiniętych przez QEM, a lepsze
   pokrycie (niższy CD) często je zwiększa. Sieć z weryfikacją utrzymuje je na
   poziomie QEM (+0,7°). Dopiero zmiana topologii, np. zachowanie obu stron
   cienkich płyt, mogłaby je wyraźnie poprawić.
5. **Ograniczenia:** sieć nie odtworzy usuniętych składowych (table_0490), a
   jakość nadal wyraźnie ustępuje optymalizacji per-siatka (CD × 0,64 na teście),
   która jest jednak ~100× wolniejsza. Przy 40 siatkach treningowych widać lekkie
   przeuczenie (krzywa testowa na `training_curves.png` jest najlepsza po
   ~250 krokach), ale wyboru checkpointu na teście świadomie nie robimy.
6. **Najprostszy realny zysk kompresji** to precyzja zapisu: 4 cyfry zamiast 10
   dają +40% stopnia kompresji bez straty jakości.

![training_curves](figures/training_curves.png)
