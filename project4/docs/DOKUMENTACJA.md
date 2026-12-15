# SIGK – projekt 4: Kompresja siatek 3D – dokumentacja

## 1. Zadanie i dane

Celem jest sieć neuronowa (PyTorch) do kompresji siatek 3D, czyli zmniejszenia
liczby wierzchołków, krawędzi i ścian, przy jak najmniejszym pogorszeniu
jakości. Zgodnie z poleceniem do redukcji siatki używamy skryptu `decimate_mesh`
(algorytm QEM, cel: 10% ścian). Wynik skryptu jest pierwszym wierszem tabeli, a
sieć ma go poprawić.

**Dane:** [ModelNet10_small](https://huggingface.co/datasets/MichielBontenbal/ModelNet10_small),
10 klas × 5 modeli. **Trening na 4 pierwszych modelach** każdej klasy (40 siatek),
**test na ostatnim** (10 siatek). Do sprawdzania, czy sieć się uczy, używamy
dodatkowo walidacji: trening na 3 modelach, sprawdzanie na 4. Siatki testowe
nie są używane do treningu ani do doboru parametrów.

## 2. Rozwiązanie w skrócie

```mermaid
flowchart LR
    A[oryginał] --> B["decimate_mesh 10%<br/>(skrypt z polecenia)"]
    B --> C["sieć kompresująca<br/>usuwa kolejne krawędzie"]
    C --> D["sieć korygująca<br/>przesuwa wierzchołki"]
    D --> E[plik .off]
    A -. "kontrola jakości:<br/>błąd ≤ 1,1 × błąd QEM" .-> C
```

1. **`decimate_mesh`** zmniejsza siatkę do ~10% ścian.
2. **Sieć kompresująca** usuwa kolejne krawędzie, czyli zwija dwa wierzchołki w
   jeden. Dla każdej krawędzi przewiduje, o ile pogorszyłyby się odległość
   Chamfera i zgodność normalnych, gdyby tę krawędź usunąć. Usuwane są najtańsze.
3. **Kontrola jakości:** po każdej rundzie mierzymy rzeczywisty błąd względem
   oryginału. Kończymy, zanim Chamfer albo błąd normalnych przekroczy o 10% wartość
   dla siatki z `decimate_mesh`.
4. **Sieć korygująca** przesuwa wierzchołki, żeby siatka lepiej pasowała do
   oryginału. Nie zmienia liczby ścian. Jej wynik przyjmujemy tylko wtedy, gdy
   Chamfer spada, a błąd normalnych nie rośnie.

Sieć ma dostęp do oryginału podczas kompresji. Jest to naturalne, bo kompresor
zawsze ma plik, który kompresuje. Odbiorca dostaje tylko wynikowy plik `.off`.

## 3. Dlaczego da się zmniejszyć siatkę bardziej niż `decimate_mesh`

`decimate_mesh` często nie osiąga zadanych 10%. Na siatkach z modeli CAD
(otwarte brzegi, wiele osobnych części) zatrzymuje się wcześniej. Średni stopień
kompresji na siatkach testowych wynosi tylko 6,1, a niektóre siatki (wanna,
krzesło) zmniejszają się zaledwie 1,3 raza. Jednocześnie na dużych płaskich
powierzchniach QEM zostawia wiele zbędnych trójkątów.

![decimation floor](figures/decimation_floor.png)

## 4. Sieć kompresująca

**Wejście:** siatka (wierzchołki, krawędzie) oraz próbki punktów z powierzchni
oryginału.

**Budowa** (`meshnet/collapse_net.py`):
- dla każdego wierzchołka: położenie, normalna, informacja, które fragmenty
  oryginału są w pobliżu i czy są dobrze pokryte (PointNet na 32 najbliższych
  punktach oryginału),
- 6 warstw grafowych (EdgeConv) przekazujących informację między sąsiednimi
  wierzchołkami,
- dla każdej krawędzi i każdego wariantu jej usunięcia (nowy wierzchołek w
  miejscu jednego z końców albo w środku krawędzi) sieć przewiduje dwie liczby:
  przyrost odległości Chamfera i przyrost błędu normalnych.

**Dane uczące:** dla siatek treningowych liczymy „prawdziwy” koszt każdej
krawędzi, symulując jej usunięcie i mierząc zmianę błędu względem oryginału.
To dokładne, ale wolne (~80 s na siatkę), dlatego uczymy sieć to przewidywać.
Dane obejmują 1735 stanów siatek (40 siatek treningowych, kilka poziomów
uproszczenia). Wygenerowanie ich trwa ~30 minut.

**Trening:** 6000 kroków (~17 min na RTX 5050). Funkcja straty to błąd
bezwzględny między przewidzianym a prawdziwym kosztem (w skali logarytmicznej).
Najtańsze krawędzie, czyli te, które faktycznie zostaną usunięte, mają większą
wagę. Augmentacja to obroty i odbicia lustrzane.

![training](figures/training.png)

Na walidacji korelacja rang między przewidzianym a prawdziwym kosztem wynosi
0,74. Sieć dobrze rozpoznaje, które krawędzie są tanie, a które drogie.

**Sieć korygująca** (`meshnet/models.py`) ma podobną budowę. Zamiast kosztów
krawędzi przewiduje przesunięcie każdego wierzchołka w stronę oryginału.
Uczona jest bezpośrednio na odległości Chamfera i zgodności normalnych.

## 5. Metryki

- **Stopień kompresji** = rozmiar pliku `.off` oryginału / rozmiar pliku `.off`
  po kompresji (ten sam format zapisu).
- **Odległość Chamfera:** średnia odległość punktów jednej powierzchni od
  drugiej, liczona w obie strony.
- **Kątowe RMSE:** funkcja `compute_normal_error` z polecenia.

Oryginał jest znormalizowany tak samo jak siatka z `decimate_mesh` (zgodnie z
poleceniem).

## 6. Wyniki

### 6.1 Średnio na 10 siatkach testowych

| Metoda | St. kompresji ↑ | Chamfer ↓ | Kątowe RMSE ↓ | Liczba ścian |
|---|---|---|---|---|
| `decimate_mesh` 10% | 6,10 | 0,0382 | 47,3° | 999 |
| **nasza sieć** | **24,34** | **0,0368** | 48,4° | 262 |

- **Pliki są średnio 4 razy mniejsze** niż po samym `decimate_mesh` (mediana
  dla siatek: 2,75 razy).
- **Odległość Chamfera praktycznie się nie zmienia.** Średnia jest nawet o 4%
  niższa, ale to głównie zasługa jednej siatki (toilet), na której sieć
  korygująca wyraźnie poprawiła wynik. Typowo (mediana) Chamfer rośnie o ~6%.
- **Kątowe RMSE rośnie o ~1°**, czyli praktycznie bez zmian.
- Kompresja jednej siatki trwa średnio 7,5 s.

### 6.2 Tabela z polecenia (wszystkie siatki testowe)

| Siatka | St. kompresji | Chamfer | Kątowe RMSE [°] |
|---|---|---|---|
| bathtub_0154 (decimate_mesh 10%) | 1,33 | 0,0001 | 4,75 |
| bathtub_0154 (nasza sieć) | 1,71 | 0,0001 | 6,24 |
| bed_0610 (decimate_mesh 10%) | 6,11 | 0,0112 | 36,55 |
| bed_0610 (nasza sieć) | 16,56 | 0,0119 | 38,25 |
| chair_0984 (decimate_mesh 10%) | 1,29 | 0,0085 | 27,21 |
| chair_0984 (nasza sieć) | 1,36 | 0,0088 | 28,31 |
| desk_0255 (decimate_mesh 10%) | 1,71 | 0,0947 | 101,49 |
| desk_0255 (nasza sieć) | 24,23 | 0,1001 | 103,63 |
| dresser_0278 (decimate_mesh 10%) | 7,13 | 0,0001 | 40,47 |
| dresser_0278 (nasza sieć) | 56,38 | 0,0002 | 40,56 |
| monitor_0557 (decimate_mesh 10%) | 11,34 | 0,0356 | 42,33 |
| monitor_0557 (nasza sieć) | 24,11 | 0,0375 | 43,46 |
| night_stand_0276 (decimate_mesh 10%) | 10,73 | 0,0049 | 23,74 |
| night_stand_0276 (nasza sieć) | 29,90 | 0,0036 | 26,03 |
| sofa_0778 (decimate_mesh 10%) | 10,67 | 0,0185 | 80,31 |
| sofa_0778 (nasza sieć) | 64,85 | 0,0205 | 82,01 |
| table_0490 (decimate_mesh 10%) | 1,85 | 0,0584 | 51,58 |
| table_0490 (nasza sieć) | 5,91 | 0,0628 | 53,53 |
| toilet_0393 (decimate_mesh 10%) | 8,82 | 0,1500 | 64,56 |
| toilet_0393 (nasza sieć) | 18,33 | 0,1226 | 62,41 |
| | | | |
| **średnia (decimate_mesh 10%)** | 6,10 | 0,0382 | 47,30 |
| **średnia (nasza sieć)** | 24,34 | 0,0368 | 48,44 |

![per mesh](figures/per_mesh.png)

Zysk zależy od kształtu. Meble z dużymi płaskimi ścianami (szafka, sofa,
biurko, szafka nocna) zmniejszają się kilkanaście–kilkadziesiąt razy bardziej
niż po QEM. Wanna i krzesło zmniejszają się niewiele: QEM zostawił je prawie
nietknięte i bardzo dokładne (Chamfer ~0,0001), więc budżet 10% pozwala usunąć
tylko nieliczne krawędzie.

### 6.3 Przykłady

![examples](figures/examples.png)

- **dresser i night_stand:** sieć usuwa zbędne trójkąty z płaskich ścian, a
  kształt zostaje zachowany.
- **toilet:** sieć korygująca poprawiła dopasowanie, więc wynik jest mniejszy i
  dokładniejszy niż po QEM.
- **desk (ograniczenie metody):** `decimate_mesh` już zniszczył tę siatkę
  (Chamfer 0,095, kątowe RMSE 101°). Budżet liczony względem tak złej siatki
  pozwolił zredukować biurko do 7 ścian. Chamfer wzrósł tylko o 6%, ale kształt
  jest nierozpoznawalny.

### 6.4 Mniejszy plik przy tej samej jakości

Budżet jakości (10%) można zmieniać. Wykres pokazuje, że nawet bardziej
agresywny `decimate_mesh` (ratio 2,5–7,5%) nie zbliża się do wyniku sieci: utyka
na stopniu kompresji ~4,7 i ma przy tym większy błąd.

![rate distortion](figures/rate_distortion.png)

## 7. Czy potrzebna jest sieć?

Dwa porównania kontrolne (bez sieci korygującej, żeby porównywać tylko wybór
usuwanych krawędzi):

| Metoda | St. kompresji (śr. geom.) | Chamfer | Kątowe RMSE |
|---|---|---|---|
| `decimate_mesh` 10% | 4,40 | 0,0382 | 47,3° |
| QEM uruchomiony drugi raz | 5,51 | 0,1302 | 55,3° |
| ta sama kontrola jakości + klasyczny wzór QEM zamiast sieci | 12,21 | 0,0412 | 48,8° |
| ta sama kontrola jakości + sieć kompresująca | **13,89** | 0,0412 | 49,1° |

- **Drugie uruchomienie QEM nie działa:** prawie nie zmniejsza siatki, a mimo to
  pogarsza Chamfera ponad 3 razy. QEM nie zna oryginału, więc nie wie, co może
  bezpiecznie usunąć.
- **Sieć wybiera krawędzie lepiej niż klasyczny wzór:** przy tej samej jakości
  daje o 14% wyższy stopień kompresji. Duża część zysku pochodzi jednak z samej
  kontroli jakości. Z klasycznym wzorem też działa ona dobrze, a sieć dokłada
  do tego swoje 14%.

## 8. Ograniczenia

- **Sieć korygująca została zaakceptowana tylko na 2 z 10 siatek** (toilet,
  night_stand). Na pozostałych pogorszyłaby zgodność normalnych, więc
  zostawiamy wynik sieci kompresującej.
- **Budżet jest liczony względem wyniku `decimate_mesh`.** Gdy QEM już zniszczył
  siatkę (desk), sieć może ją uprościć jeszcze bardziej. Średni Chamfer tego nie
  pokazuje, bo mierzy średnią, a nie rozpoznawalność kształtu. Podobnie na sofie
  znikają podłokietniki.
- **Na siatkach prawie idealnych** (bathtub, dresser: Chamfer ~0,0001) końcowy
  wzrost Chamfera wynosi 22% i 53%, czyli więcej niż budżet. Bezwzględnie to
  ~0,00005, czyli wartości na granicy dokładności pomiaru. Kontrola jakości i
  metryka końcowa używają innych losowych próbek.
- **Kątowe RMSE jest duże już po QEM** (~47°). QEM skleja cienkie elementy
  (blaty, ścianki) w pojedyncze płaszczyzny, przez co część normalnych jest
  odwrócona o ~180°. Przesuwanie wierzchołków i usuwanie krawędzi tego nie
  naprawi.
- **Wybór wariantu:** sprawdziliśmy też uruchamianie sieci korygującej po każdej
  rundzie kompresji. Daje praktycznie to samo (stopień kompresji 22,4, Chamfer
  0,0373, kątowe RMSE 48,4°) i jest 4 razy wolniejsze. Wybraliśmy prostszy
  wariant.

## 9. Wnioski

Sieć zmniejsza siatki średnio **4 razy bardziej niż sam `decimate_mesh`**, przy
praktycznie niezmienionej odległości Chamfera i kątowym RMSE wyższym o ~1°.
Działa, bo `decimate_mesh` na tych siatkach zostawia wiele zbędnych trójkątów, a
sieć, mając dostęp do oryginału, rozpoznaje, które z nich można usunąć bez
utraty jakości. Nauczona sieć wybiera krawędzie lepiej niż klasyczny wzór QEM
(+14% stopnia kompresji) i jest ~11 razy szybsza niż dokładne liczenie kosztów,
na których się uczyła.

## Dodatek: pierwsza wersja projektu

Pierwsza wersja zawierała tylko sieć korygującą: przesuwała wierzchołki siatki
z `decimate_mesh` bez usuwania czegokolwiek. Obniżała Chamfera o ~14%, ale nie
zmieniała rozmiaru pliku (stopień kompresji taki sam jak po QEM), więc sama nie
realizowała kompresji. Dlatego w obecnym rozwiązaniu jest tylko ostatnim krokiem.
