# SIGK – Projekt 3: Rendering neuralny (model oświetlenia Phonga)

**Autorzy:** Kacper Multan, Mariusz Pakulski

Celem projektu jest sieć generatywna (PyTorch), która dla zadanych parametrów sceny tworzy obraz kuli oświetlonej modelem Phonga. Obraz ma wyglądać tak, jak wynik dostarczonego renderera OpenGL. Model Phonga składa się z trzech składowych: otoczenia, czyli stałego światła pośredniego, rozproszenia, które daje matowe cieniowanie, oraz odbicia, które daje rozbłysk. Sieć musi więc nauczyć się nie tylko, gdzie narysować kulę, ale też jak ją oświetlić.

Wybraliśmy **warunkowy GAN** (generator U-Net i dyskryminator PatchGAN). Sieć jest połączona z rendererem: okno `NeuralPhongWindow` losuje scenę, renderuje referencję shaderem i równolegle uruchamia sieć. Wyniki porównujemy z referencją metrykami FLIP, LPIPS, SSIM i odległością Hausdorffa na krawędziach z detektora Canny'ego.

![Demo: renderer + sieć](figures/demo_renderer.png)

*Rys. 1. Demo: referencja z renderera OpenGL, wynik sieci i mapa błędu FLIP dla tej samej sceny.*

## 1. Scena i zbiór danych

Renderer rysuje siatkę kuli o promieniu 1. Shader `phong.frag` liczy `I = ka·Ia + kd·max(L·N, 0)·Id + ks·max(R·V, 0)^n·Is`. Parametry są zgodne z treścią zadania:

| Parametr | Wartość |
|---|---|
| położenie kuli, położenie światła | losowe, każda składowa z ⟨−20, 20⟩ |
| kd (kolor rozproszenia) | losowy, każda składowa z ⟨0, 255⟩ |
| n (połyskliwość) | losowa z [3, 20] |
| ka, ks | [76, 76, 76], [255, 255, 255] |
| Ia, Id, Is | [25, 25, 25], [255, 255, 255], [255, 255, 255] |
| kamera | stała: (5, 5, 15) → (0, 0, 0), FOV 45° |

Shader miał wpisane przybliżenia 0,3 i 0,1. Zmieniliśmy je na dokładne 76/255 i 25/255 z treści zadania. Kula nie jest skalowana ani obracana.

Losowanie dodaliśmy w `PhongWindow.on_render`, zgodnie ze wskazówką z treści zadania. Każda klatka to nowa scena. Renderer w trybie bez okna generuje 3000 obrazów 128×128 w ok. 6 s i zapisuje parametry każdej sceny do `params.jsonl`.

Konwencję kamery sprawdziliśmy niezależnie. W `nr/scene.py` napisaliśmy analityczny ray-tracer idealnej kuli z tą samą kamerą. Jego obrazy pokrywają się z rendererem OpenGL: maski kuli różnią się o 0–1 piksel, a kolor o ok. 1/255. Ray-tracer służy tylko do testów i do badania metryk. Zbiór danych powstaje wyłącznie w dostarczonym rendererze.

**Sytuacje zdegenerowane (wskazówka 2).** Same przedziały ⟨−20, 20⟩ dopuszczają sceny, z których sieć niczego się nie nauczy:

- **kula poza kadrem lub za kamerą.** Kamera widzi tylko mały stożek sześcianu ⟨−20, 20⟩³, więc przy losowaniu bez ograniczeń ok. 80% scen to pusty, czarny obraz;
- **kamera wewnątrz kuli lub tuż przy niej.** Kamera stoi w punkcie (5, 5, 15), czyli wewnątrz przedziału, więc kula może ją „połknąć”;
- **światło wewnątrz kuli.** Cała widoczna powierzchnia ma wtedy tylko kolor otoczenia. Model Phonga nie liczy cieni, więc taka scena jest i tak niefizyczna.

Dlatego losujemy z odrzucaniem (`nr/scene.py: is_valid`). Odrzucamy scenę, gdy kamera jest bliżej kuli niż R + 1, światło bliżej niż 1,25 R, kula leży za kamerą albo rzut środka kuli wypada poza obraz. Z 15 103 losowań zaakceptowano 3000:

| Powód odrzucenia | Liczba scen |
|---|---|
| środek kuli poza kadrem | 10 643 |
| kula za kamerą | 1 445 |
| kamera w kuli lub przy niej | 12 |
| światło w kuli | 3 |

Dzięki ostatniemu warunkowi kula leży w losowym miejscu kadru, a nie na jego środku (wskazówka 3), i może być częściowo ucięta przez krawędź obrazu.

![Sytuacje zdegenerowane](figures/degenerate.png)

*Rys. 2. Sceny, które dopuszczają surowe przedziały losowania.*

**Kule są małe.** Przy stałej kamerze i odległościach rzędu 15–35 jednostek mediana wielkości kuli to 82 piksele, czyli ok. 0,5% kadru. Ta cecha zbioru wpływa zarówno na trening (rozdz. 2), jak i na zachowanie metryk (rozdz. 4). Podział zbioru jest losowy, ze stałym ziarnem: 2200 obrazów treningowych, 200 walidacyjnych do wyboru najlepszego checkpointu i **600 testowych (20%)**, na których liczymy wszystkie wyniki.

## 2. Metoda

**Kodowanie parametrów (wskazówka 1).** Sieć dostaje 10 liczb: położenie kuli, położenie światła, kolor rozproszenia i połyskliwość. Porównaliśmy trzy sposoby ich zapisu. W każdym parametry są rozpropagowane na mapy 128×128, do których dodajemy współrzędne piksela.

| Kodowanie | Co dostaje sieć |
|---|---|
| `raw` | surowe parametry w układzie świata |
| `camera` (względne) | środek kuli w układzie kamery i jego rzut na ekran, rozmiar kątowy kuli, kierunek i odległość światła względem kuli |
| `geometric` | `camera` + mapa q: przesunięcie promienia kamery względem kierunku do środka kuli |

W układzie świata jasność piksela zależy od parametrów w mocno nieliniowy sposób. Sieć musiałaby sama nauczyć się rzutu perspektywicznego, choć jest on stały, bo kamera się nie rusza. Zapis względny zdejmuje tę część zadania z sieci. Mapa q idzie dalej: zachodzi |q| < 1 dokładnie tam, gdzie promień trafia w kulę, więc mapa od razu podaje położenie i rozmiar sylwetki na obrazie. Nie zawiera jednak cieniowania. Normalne, oświetlenie, odbłysk i kolor sieć musi policzyć sama.

![Mapy kodowania geometric](figures/encoding.png)

*Rys. 3. Mapy wejściowe kodowania geometrycznego.*

**Architektura (pix2pix):**
- **Generator:** U-Net z 4 poziomami (128 → 8 px) i blokami rezydualnymi, 6,8 mln parametrów, sigmoida na wyjściu. Gałąź pełnej rozdzielczości liczy cieniowanie dla każdego piksela, a poziomy zgrubne dają duże pole recepcyjne, potrzebne, gdy sieć sama musi znaleźć kulę. Generator jest deterministyczny, bez szumu na wejściu, bo dla danych parametrów istnieje dokładnie jeden poprawny obraz.
- **Dyskryminator:** PatchGAN 70×70 ze spectral norm, 2,8 mln parametrów. Jest warunkowy, czyli dostaje te same mapy co generator i obraz, prawdziwy albo wygenerowany. Ocenia więc, czy obraz pasuje do parametrów, a nie tylko czy wygląda realistycznie.
- **Straty:** LSGAN dla dyskryminatora oraz `L_G = 100 · L_rec + L_adv` dla generatora.
- **Trening:** Adam (lr 2·10⁻⁴), batch 32, 150 epok, ok. 30 min na RTX 5060 Ti. Tempo uczenia jest stałe przez pierwszą połowę, potem maleje liniowo do zera. Jako wynik bierzemy uśrednione wagi generatora (EMA) z epoki o najmniejszym błędzie na kuli w zbiorze walidacyjnym.

**Pułapka „czarnego obrazu”.** Pierwsza wersja straty rekonstrukcji używała samego L1 na całym obrazie i na obszarze kuli. Po 50 epokach generator zwracał całkowicie czarne obrazy, nawet z kodowaniem geometrycznym, które podaje sylwetkę wprost. Przyczyna: L1 prowadzi do mediany. Kula zajmuje mniej niż 1% kadru, a ponad połowa pikseli jej obszaru jest prawie czarna, bo to ciemna strona kuli i jej brzeg. Mediana jest więc czarna i „wszystko czarne” staje się silnym minimum. Rozwiązaniem jest dodatkowy składnik liczony tylko na obszarze kuli, z błędem średniokwadratowym, który dąży do średniej, a nie do mediany:

```
L_rec = L1(obraz) + L1(kula) + 5 · MSE(kula)
```

Składnik na kuli jest uśredniany tylko po jej pikselach, więc mała kula waży tyle samo co całe tło. Po tej zmianie błąd na kuli w walidacji spada stabilnie od pierwszych epok.

**GAN v2.** W pierwszej wersji straty dyskryminatora i generatora szybko stawały na poziomie zgadywania. PatchGAN zwraca mapę ocen dla fragmentów obrazu, a strata to jej średnia. Ponad 95% fragmentów widzi tylko czarne tło, identyczne w obrazie prawdziwym i wygenerowanym, więc sygnał z kilku fragmentów z kulą ginie w średniej. Wersja v2 wprowadza trzy zmiany:
- strata adwersarialna jest liczona tylko na fragmentach, które widzą kulę albo jasne piksele w wyniku sieci. Dyskryminator ocenia więc też „mgłę”, którą generator czasem rysuje na tle;
- feature matching: generator dopasowuje także cechy pośrednie dyskryminatora, co stabilizuje trening;
- najlepszy checkpoint wybieramy po LPIPS zamiast po L1, bo L1 z definicji premiuje rozmycie.

## 3. Wyniki

Zbiór testowy to 600 obrazów, metryki liczymy na całym kadrze 128×128 i uśredniamy po obrazach:
- **FLIP:** oficjalny pakiet NVlabs, tryb LDR;
- **LPIPS:** sieć AlexNet;
- **SSIM:** biblioteka skimage, na 3 kanałach;
- **Hausdorff:** symetryczna odległość Hausdorffa między pikselami krawędzi z `cv2.Canny(50, 150)`. Gdy w jednym z obrazów nie ma krawędzi, metryka jest nieokreślona i przyjmujemy przekątną obrazu, 181 px.

Wynik sieci jest zaokrąglany do 8 bitów, tak jak obraz z renderera.

| Metoda | FLIP ↓ | LPIPS ↓ | SSIM ↑ | Hausdorff [px] ↓ |
|---|---|---|---|---|
| **neural renderer** (cGAN, geometric) | **0,0014** | 0,0022 | 0,9989 | 2,05 |
| bez GAN, geometric | **0,0014** | **0,0021** | **0,9990** | **1,78** |
| cGAN v2, camera | 0,0050 | 0,0348 | 0,9876 | 6,23 |
| bez GAN, camera | 0,0081 | 0,0400 | 0,9732 | 6,19 |
| cGAN, raw | 0,0058 | 0,0552 | 0,9851 | 13,52 |
| *czarny obraz (punkt odniesienia)* | 0,0072 | 0,1795 | 0,9848 | 181,02 |
| *ray-tracing idealnej kuli (dolna granica błędu)* | 0,0001 | 0,0000 | 1,0000 | 0,28 |

*Tabela 1. Wyniki na zbiorze testowym. Pełna tabela wszystkich 9 wariantów, także na wycinku 64×64 wokół kuli, jest w `results/table.md`.*

Dwa ostatnie wiersze to punkty odniesienia bez uczenia. Czarny obraz pokazuje, ile metryki dają za pustą scenę. Ray-tracing idealnej kuli różni się od referencji tylko fasetowaniem siatki i rasteryzacją, więc wyznacza praktycznie najlepszy możliwy wynik.

Model główny jest bliski tej granicy. Mediana LPIPS wynosi 0,0006, a mediana odległości Hausdorffa 1 px. Sieć odtwarza położenie, kolor, cieniowanie i rozbłysk, a jej wynik jest wizualnie nieodróżnialny od referencji.

![Porównanie wizualne](figures/comparison.png)

*Rys. 4. Wycinki 64×64 wokół kuli, od najmniejszej do największej: referencja, cGAN z trzema kodowaniami, sieć bez GAN i mapa błędu FLIP modelu głównego.*

**Obserwacje:**
1. **Kodowanie parametrów jest najważniejszą decyzją.** Na wycinku wokół kuli kodowanie geometryczne ma LPIPS 0,0046, a względne 0,093, czyli 20 razy więcej. Warianty `camera` i `raw` trafiają w położenie i kolor, ale kula jest rozmyta, a odbłysk rozlany. Największe kule wychodzą wręcz jako plamy (rys. 4, ostatni wiersz). Zapis względny jest lepszy od surowego we wszystkich metrykach.
2. **Warianty `camera` i `raw` nie są zbieżne po 150 epokach.** Ich krzywe walidacyjne wciąż spadały, więc dłuższy trening by je poprawił. Kodowanie geometryczne osiąga końcowy błąd wariantu `camera` już po ok. 25 epokach.
3. **Błąd rośnie z wielkością kuli.** Duże kule są w zbiorze rzadkie, a zawierają najwięcej szczegółów: ostrą granicę cienia i duży rozbłysk.
4. **Najgorsze przypadki to światło za kulą.** Referencja ma wtedy na brzegu sylwetki pojedyncze jasne piksele, czyli aliasing rasteryzacji odbłysku. Sieć rysuje zamiast nich gładki pierścień. Fizycznie to raczej lepszy obraz, ale metryki porównujące z referencją karzą go jako błąd.

**Kiedy GAN pomaga?** Żeby odpowiedzieć uczciwie, dla każdego kodowania wytrenowaliśmy tę samą sieć z tą samą stratą rekonstrukcji, raz z dyskryminatorem i raz bez niego. Obie oceniamy na tych samych 600 obrazach, a istotność różnic sprawdzamy testem Wilcoxona dla par.
- **Przy kodowaniu względnym GAN v2 wygrywa.** Pokonuje sieć bez dyskryminatora na 78–87% obrazów testowych: FLIP o 21% mniej, LPIPS o 13% mniej, a kula ma o 40% więcej szczegółów. Gdy sieć nie zna dokładnego położenia kuli, strata L1 uśrednia możliwe odpowiedzi i daje rozmytą kulę. Dyskryminator karze takie rozmycie.
- **Część zysku to czystsze tło.** Bez GAN 0,92% pikseli tła ma słabą „mgłę”, a z GAN v2 tylko 0,27%. Dyskryminator łatwo ją rozpoznaje, bo w prawdziwych obrazach tło jest idealnie czarne.
- **Hausdorff nie pokazuje przewagi GAN.** Ostrzejsza kula ma wyraźną krawędź, więc gdy położenie jest lekko błędne, krawędź trafia w złe miejsce. To kompromis między ostrością a dokładnością położenia.
- **Przy kodowaniu geometrycznym oba warianty są równoważne.** Generator dostaje sylwetkę wprost i sama strata rekonstrukcji rozwiązuje zadanie, więc dyskryminator nie ma czego poprawiać.

![GAN vs L1: wycinki](figures/gan_vs_l1_crops.png)

*Rys. 5. Ta sama sieć bez dyskryminatora i z GAN v2, przy kodowaniu względnym i surowym. Przy kodowaniu względnym GAN rysuje ostrzejszą kulę i wyraźniejszy odbłysk.*

## 4. Czy metryki dobrze oddają jakość?

**Nie wszystkie i nie w każdych warunkach.** Żeby to sprawdzić, zastosowaliśmy do 150 obrazów referencyjnych zniekształcenia o znanej szkodliwości dla oglądającego i sprawdziliśmy, czy metryki ustawiają je w sensownej kolejności:

| Zniekształcenie | FLIP ↓ | LPIPS ↓ | SSIM ↑ | Hausdorff [px] ↓ |
|---|---|---|---|---|
| przesunięcie o 3 px | 0,0075 | 0,0221 | 0,9860 | 3,01 |
| szum σ = 0,02 (ledwo widoczny) | 0,0394 | 0,1019 | **0,5452** | 1,79 |
| zły kolor kuli | 0,0058 | 0,0458 | 0,9951 | 1,47 |
| 1 jasny piksel w tle | 0,0009 | 0,0252 | 0,9968 | **84,11** |
| **brak kuli (czarny obraz)** | 0,0081 | 0,1859 | **0,9834** | 181,02 |

*Tabela 2. Reakcja metryk na kontrolowane zniekształcenia.*

![Badanie metryk](figures/metric_study.png)

*Rys. 6. Reakcja metryk na zniekształcenia, na całym obrazie (góra) i na wycinku wokół kuli (dół).*

- **SSIM jest tu najsłabszą metryką.** Obraz bez kuli dostaje 0,98, tyle co słabe sieci, a ledwo widoczny szum obniża wynik do 0,55. SSIM uśrednia lokalne podobieństwo po całym kadrze, w którym tło to 99% pikseli. Na płaskim, czarnym tle jest przy tym bardzo czuły na szum. Prawie nie zauważa też zmian koloru.
- **FLIP** powstał do oceny renderingu i jego mapa błędu bardzo dobrze pokazuje, gdzie jest błąd. Jako średnia po pikselach zależy jednak od tego, jaką część kadru zajmuje obiekt. Brak całej kuli wychodzi lepiej niż ledwo widoczny szum.
- **LPIPS** najlepiej zgadza się z oceną człowieka: brak kuli jest najgorszy, potem szum, zły kolor, a na końcu drobne przesunięcia. Jako jedyny wyraźnie odróżnia słabe sieci od czarnego obrazu. Słabości: pojedynczy jasny piksel w tle ocenia gorzej niż brak odbłysku, a sieć, na której się opiera, była uczona na zdjęciach, a nie na renderach.
- **Hausdorff** mierzy tylko geometrię konturów. Nie widzi koloru ani jasności, a jeden zabłąkany piksel daje 84 px. Nie jest określony, gdy w obrazie nie ma krawędzi, a wynik zależy od progów detektora Canny'ego. Jako jedyny wprost karze jednak brak lub rozmycie konturu.
- **Wszystkie metryki zakładają idealną referencję**, choć rasteryzacja siatki ma aliasing. Karzą więc sieć za gładszy, „ładniejszy” wynik.

Zalecenia: przy małym obiekcie na jednolitym tle liczyć metryki na wycinku wokół obiektu, opierać się głównie na LPIPS i mapie błędu FLIP, Hausdorffa traktować tylko jako miarę geometrii, a SSIM jako mylący.

## 5. Wnioski

1. **Neuralny renderer działa.** Warunkowy GAN połączony z rendererem OpenGL osiąga FLIP 0,0014, LPIPS 0,0022, SSIM 0,999 i Hausdorff 2,05 px na 600 obrazach testowych, czyli wynik bliski idealnemu.
2. **Zapis parametrów decyduje o wyniku.** Parametry względne są lepsze od surowych, a dodanie mapy sylwetki zmniejsza LPIPS 20 razy przy tej samej sieci i tym samym czasie treningu.
3. **Surowe przedziały losowania trzeba ograniczyć.** Bez odrzucania ok. 80% scen nie zawiera kuli w kadrze.
4. **Mały obiekt wymaga dopasowania strat.** Sama strata L1 prowadzi do czarnych obrazów, a dyskryminator bez maski nie widzi kuli.
5. **GAN pomaga, gdy regresja jest niepewna.** Przy kodowaniu względnym daje ostrzejszą kulę i czystsze tło, a przy geometrycznym nie ma czego poprawiać. Dobre kodowanie wejścia daje dużo więcej niż strata adwersarialna.
6. **Nie wszystkie metryki dobrze oddają jakość.** SSIM i średni FLIP nie odróżniają braku obiektu od słabego renderu, Hausdorff jest ślepy na kolor, a LPIPS najlepiej odpowiada ocenie wizualnej.
