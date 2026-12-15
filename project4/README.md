# SIGK – projekt 4: Kompresja siatek 3D

Sieć neuronowa (PyTorch) poprawiająca siatki zdecymowane skryptem z instrukcji
(QEM, 10% ścian). Sieć **przesuwa wierzchołki** zdecymowanej siatki tak, żeby
lepiej przybliżała oryginał. Liczba wierzchołków i ścian (a więc rozmiar pliku)
się nie zmienia, a odległość Chamfera wyraźnie spada. Dane: ModelNet10_small
(10 klas × 5 modeli). Trening na 4 pierwszych modelach każdej klasy, test na
ostatnim (10 siatek).

**Dokumentacja eksperymentów, wyniki i wnioski: [docs/DOKUMENTACJA.md](docs/DOKUMENTACJA.md).**

Wyniki na 10 siatkach testowych przy 10% ścian (szczegóły i pełna tabela z instrukcji w dokumentacji):

| Metoda | St. kompresji ↑ | Chamfer ↓ | Hausdorff ↓ | Kątowe RMSE [°] ↓ | Czas / siatkę |
|---|---|---|---|---|---|
| `decimate_mesh` 10% (QEM, baseline) | 6,10 | 0,0382 | 0,289 | **47,3** | 0,05 s |
| QEM + sieć | 6,10 | 0,0375 | **0,253** | 50,2 | 0,4 s |
| QEM + sieć + weryfikacja kodera | 6,10 | **0,0330** | 0,282 | 48,0 | 1,0 s |
| ↳ zapis `.off` z 4 cyframi po przecinku | **8,52** | **0,0330** | 0,281 | 48,3 | 1,0 s |
| optymalizacja per-siatka (punkt odniesienia, bez sieci) | 6,10 | 0,0150 | 0,173 | 49,0 | 34 s |

Na zbiorze walidacyjnym (4. model każdej klasy) sieć zmniejsza Chamfera średnio
o 26% (średnia geometryczna), a wariant bez dostępu do oryginału nie poprawia nic.

## Uruchomienie (uv + just)

```bash
just sync             # uv sync – Python 3.10+, torch z CUDA 12.8 (RTX 50xx)
just download         # 50 plików .off (~13 MB) do data/raw
just prepare          # decymacja QEM (2,5–20%), normalizacja oryginałów, split
just train-final      # sieć główna (40 siatek treningowych, ~4000 kroków)
just evaluate         # results/table.md (tabela z instrukcji), per_mesh.csv, summary.csv
just rate-distortion  # krzywa rate–distortion i precyzja zapisu współrzędnych
just figures          # docs/figures/*.png
just ablations        # (opcjonalnie) ablacje na zbiorze walidacyjnym
# albo wszystko naraz:
just all
```

**Demo na jednej siatce** (np. do prezentacji): metryki, obraz porównawczy i
interaktywny podgląd 3D w przeglądarce:

```bash
just predict data/raw/sofa/sofa_0778.off            # -> results/demo/sofa_0778_{comparison.png,viewer.html,qem.off,net.off}
just predict data/raw/chair/chair_0984.off --ratio 0.05
```

Pojedynczy trening: `just train <nazwa> [opcje train.py]`, np.
`just train test_run --iters 1 --steps 500`.

## Struktura

| Plik | Zawartość |
|---|---|
| `meshnet/mesh_ops.py` | skrypt `decimate_mesh` i metryka `compute_normal_error` z instrukcji, odległość Chamfera, rozmiar pliku |
| `meshnet/geometry.py` | różniczkowalna geometria w PyTorch: próbkowanie powierzchni, odległość punkt–trójkąt, najbliższa ściana, residua, regularyzacje |
| `meshnet/models.py` | `MeshRefineNet`: GNN (EdgeConv) na krawędziach siatki + kontekst oryginału (residua + PointNet), iteracyjny „wyuczony optymalizator” |
| `meshnet/losses.py` | funkcja straty (Chamfer + normalne najbliższej ściany + regularyzacje) |
| `meshnet/data.py`, `meshnet/compress.py` | dane, podział, augmentacja; pipeline kompresji i optymalizacja per-siatka (punkt odniesienia) |
| `meshnet/render.py` | renderowanie siatek i map błędu (matplotlib, bez GPU/OpenGL) |
| `scripts/*.py` | pobieranie, przygotowanie danych, trening, ewaluacja, rate–distortion, rysunki, demo (`predict.py`) |
