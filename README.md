# Interactive Kognitywistyka

Interaktywne materiały do przedmiotu **Wprowadzenie do sztucznej inteligencji** (kognitywistyka, UMCS).
Zamiast rysować przestrzenie stanów na kartce – zmieniasz parametry problemu i od razu widzisz graf,
definicję formalną, tabelę przejść i rozwiązanie, a potem sam „chodzisz” po przestrzeni stanów.

Notebooki działają w **Google Colab** bez instalowania czegokolwiek – kliknij przycisk i uruchom komórki po kolei.

| Lab | Temat | Colab |
|---|---|---|
| 2 | Przestrzenie stanów: świat odkurzacza, pojemniki z wodą | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BartekDaniluk/kognitywistyka_intro_to_AI/blob/main/lab02_stany/01_przestrzenie_stanow.ipynb) |
| 3 | Przeszukiwanie przestrzeni stanów: BFS, DFS (iteracyjnie i rekurencyjnie) oraz głowice uwagi (Attention Heads) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BartekDaniluk/kognitywistyka_intro_to_AI/blob/main/lab03_przeszukiwanie/02_przeszukiwanie_bfs_dfs.ipynb) |
| 4 | Wieże Hanoi: przestrzeń stanów, graf (trójkąt Sierpińskiego) i porównanie z BFS / DFS | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BartekDaniluk/kognitywistyka_intro_to_AI/blob/main/lab04_hanoi/03_wieze_hanoi.ipynb) |
| 5 | Rachunek predykatów pierwszego rzędu: reprezentacja wiedzy, kwantyfikatory i pierwsze 5 zadań | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BartekDaniluk/kognitywistyka_intro_to_AI/blob/main/lab05_predykaty/04_rachunek_predykatow.ipynb) |
| 6 | Postać normalna CNF, skolemizacja, unifikacja (MGU) i wnioskowanie metodą rezolucji (Zadania 1–3) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BartekDaniluk/kognitywistyka_intro_to_AI/blob/main/lab06_rezolucja/05_cnf_rezolucja.ipynb) |

## Uruchomienie lokalnie

```bash
pip install -r requirements.txt jupyterlab
jupyter lab
```

## Struktura

- `labNN_*/` – notebook(i) dla danego laboratorium + moduł Pythona z kodem (np. `lab_states.py`).
  Pierwsza (ukryta) komórka każdego notebooka w Colabie klonuje to repozytorium i importuje kod stąd.
