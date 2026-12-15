# SIGK – projekt 4: Kompresja siatek 3D

Sieć neuronowa (PyTorch) zmniejszająca siatki 3D. Najpierw skrypt
`decimate_mesh` z polecenia redukuje siatkę do ~10% ścian. Potem **sieć
kompresująca** usuwa kolejne krawędzie, pilnując, żeby błąd względem oryginału
nie wzrósł o więcej niż 10%. Na koniec **sieć korygująca** dopasowuje położenie
wierzchołków. Dane: ModelNet10_small. Trening na 4 pierwszych modelach każdej
klasy, test na ostatnim (10 siatek).

**Dokumentacja, wyniki i wnioski: [docs/DOKUMENTACJA.md](docs/DOKUMENTACJA.md).**

Wyniki na 10 siatkach testowych (średnio):

| Metoda | St. kompresji ↑ | Chamfer ↓ | Kątowe RMSE ↓ |
|---|---|---|---|
| `decimate_mesh` 10% | 6,10 | 0,0382 | 47,3° |
| **nasza sieć** | **24,34** | **0,0368** | 48,4° |

Pliki są średnio 4 razy mniejsze niż po samym `decimate_mesh`, a Chamfer i
kątowe RMSE są praktycznie takie same.

## Uruchomienie (uv + just)

```bash
just sync             # uv sync – Python 3.10+, torch z CUDA 12.8
just download         # 50 plików .off (~13 MB) do data/raw
just prepare          # decimate_mesh, normalizacja oryginałów, podział train/test
just collapse-data    # dane uczące sieci kompresującej (~30 min)
just train-collapse   # sieć kompresująca (~25 min)
just train-refine     # sieć korygująca (~55 min)
just evaluate         # results/compress/table.md – tabela z polecenia (~40 min)
just figures          # docs/figures/*.png
# albo wszystko naraz:
just all
```

**Demo na jednej siatce** (metryki, obraz porównawczy i interaktywny podgląd 3D
w przeglądarce):

```bash
just predict data/raw/toilet/toilet_0393.off   # -> results/demo/toilet_0393_{comparison.png,viewer.html,...}
```

## Struktura

| Plik | Zawartość |
|---|---|
| `meshnet/mesh_ops.py` | skrypt `decimate_mesh` i metryka `compute_normal_error` z polecenia, Chamfer, rozmiar pliku |
| `meshnet/collapse_net.py` | **sieć kompresująca** i kontrola jakości (budżet) |
| `meshnet/collapse.py` | usuwanie (zwijanie) krawędzi z kontrolą poprawności siatki |
| `meshnet/costs.py` | dokładny koszt usunięcia krawędzi (dane uczące sieci kompresującej) |
| `meshnet/models.py`, `meshnet/losses.py` | **sieć korygująca** i jej funkcja straty |
| `meshnet/compress.py` | cały potok kompresji jednej siatki |
| `meshnet/geometry.py`, `meshnet/data.py`, `meshnet/render.py` | geometria w PyTorch, dane, rysowanie siatek |
| `scripts/*.py` | pobieranie, przygotowanie danych, trening, ewaluacja, rysunki, demo |
