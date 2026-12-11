"""
lab_resolution.py - Postac normalna koniunkcyjna (CNF), skolemizacja, unifikacja (MGU)
i wnioskowanie metoda rezolucji nie wprost dla zadan z listy lab4.pdf
("Reprezentacja wiedzy w jezyku logiki"):
  Zadanie 1: Markus, Cezar i Pompeje (formalizacja, brakujacy aksjomat, CNF, rezolucja)
  Zadanie 2: Jan, Adam, Basia i orzeszki (formalizacja, CNF, skolemizacja NT, rezolucja, co je Basia?)
  Zadanie 3: Czy Markus zyje w 2026 roku? (formalizacja czasu, 2 niezalezne sciezki dowodu rezolucyjnego)

Komponenty:
  * show_resolution_example() - diagram drzewa rezolucji (Delfiny z wykladu + dwie sciezki z Zadania 3)
  * cnf_converter_sandbox()   - interaktywny warsztat konwersji do CNF i skolemizacji + tabelki prawdy
  * resolution_exercise(seed, mode) - 3-krokowe cwiczenie interaktywne (3 buzki 😀 = 3 pkt):
      Krok 1: Formalizacja FOPL + brakujacy aksjomat (wiedza ukryta)
      Krok 2: Konwersja do CNF + zaprzeczenie tezy (NT)
      Krok 3: Prawdziwy silnik rezolucji FOPL z unifikacja MGU i drzewem dowodu SVG (wyprowadz □!)
    Dwa tryby: "exam" (📝 Egzamin - ziarno losuje problem i izomorficzny swiat, jednorazowe 🔒)
    oraz "playground" (🔓 Plac zabaw - wybor dowolnego z 3 zadan, wersja bazowa/losowa, podpowiedzi i pelny katalog).
"""
from __future__ import annotations

import json
import os
import random
import sys
import uuid

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

_HERE = os.path.dirname(os.path.abspath(__file__))
for _sub in ("lab02_stany", "lab03_przeszukiwanie", "lab04_hanoi", "lab05_predykaty"):
    _p = os.path.normpath(os.path.join(_HERE, "..", _sub))
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

MODES = ("exam", "playground")


# --------------------------------------------------------------------------
# 1. Wizualizacja Matplotlib: Drzewo rezolucji (Delfiny + 2 sciezki Zad. 3)
# --------------------------------------------------------------------------
def show_resolution_example():
    """Rysuje dwa drzewa rezolucji obok siebie:
    (a) Klasyczny przyklad 'Delfiny' z wykladu (reprezentacja_wiedzy.pdf),
    (b) Porownanie dwoch niezaleznych sciezek dowodu w Zadaniu 3 (Czy Markus zyje w 2026?)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.9))
    fig.patch.set_facecolor("#ffffff")

    def draw_node(ax, x, y, w, h, title, body, fc="#ffffff", ec="#495057", tc="#212529", lw=1.8, fs=8.5):
        box = FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            fc=fc,
            ec=ec,
            lw=lw,
            zorder=3,
        )
        ax.add_patch(box)
        if title:
            ax.text(x, y + h * 0.22, title, ha="center", va="center", fontsize=fs - 0.5, weight="bold", color=ec, zorder=4)
            ax.text(x, y - h * 0.16, body, ha="center", va="center", fontsize=fs, weight="bold", color=tc, zorder=4)
        else:
            ax.text(x, y, body, ha="center", va="center", fontsize=fs + 0.5, weight="bold", color=tc, zorder=4)

    def draw_edge(ax, p1, p2, label="", col="#495057", lx_off=0.0, ly_off=0.0):
        ax.annotate(
            "",
            xy=p2,
            xytext=p1,
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, shrinkA=2, shrinkB=2),
            zorder=2,
        )
        if label:
            mx = (p1[0] + p2[0]) / 2 + lx_off
            my = (p1[1] + p2[1]) / 2 + ly_off
            ax.text(
                mx,
                my,
                label,
                ha="center",
                va="center",
                fontsize=7.6,
                weight="bold",
                color="#1864ab",
                bbox=dict(boxstyle="round,pad=0.16", fc="#e7f5ff", ec="#74c0fc", lw=0.9),
                zorder=5,
            )

    # --- Panel A: Delfiny (wyklad reprezentacja_wiedzy.pdf) ---
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 7.6)
    ax1.axis("off")
    ax1.set_title(
        "(a) Przykład z wykładu: „Delfiny” (dowód nie wprost metodą rezolucji)",
        fontsize=10.8,
        weight="bold",
        color="#212529",
        pad=8,
    )

    # Top row: clauses
    draw_node(ax1, 1.05, 6.7, 1.65, 0.85, "C3a", "D(A)", fc="#f8f9fa", ec="#495057")
    draw_node(ax1, 3.05, 6.7, 2.0, 0.85, "C2", "¬D(v) ∨ ¬L(v)", fc="#f8f9fa", ec="#495057")
    draw_node(ax1, 5.3, 6.7, 2.0, 0.85, "C1", "¬R(u) ∨ L(u)", fc="#f8f9fa", ec="#495057")
    draw_node(ax1, 7.25, 6.7, 1.45, 0.85, "C3b", "I(A)", fc="#f8f9fa", ec="#495057")
    draw_node(ax1, 9.0, 6.7, 1.8, 0.85, "NT (zaprz. tezy)", "¬I(w) ∨ R(w)", fc="#fff4e6", ec="#e8590c")

    # Resolvents
    draw_node(ax1, 8.1, 5.1, 1.9, 0.8, "C5", "R(A)", fc="#e7f5ff", ec="#1971c2")
    draw_node(ax1, 6.7, 3.6, 1.9, 0.8, "C6", "L(A)", fc="#e7f5ff", ec="#1971c2")
    draw_node(ax1, 4.9, 2.1, 2.0, 0.8, "C7", "¬D(A)", fc="#e7f5ff", ec="#1971c2")
    draw_node(ax1, 2.9, 0.72, 2.7, 0.85, "C8 = □ (SPRZECZNOŚĆ)", "□  ⇒  QED ✔", fc="#ebfbee", ec="#2f9e44", tc="#2b8a3e", lw=2.3)

    draw_edge(ax1, (7.25, 6.26), (7.75, 5.52))
    draw_edge(ax1, (9.0, 6.26), (8.45, 5.52), "{w ↦ A}", lx_off=0.45, ly_off=0.05)

    draw_edge(ax1, (5.3, 6.26), (6.3, 4.02), "{u ↦ A}", lx_off=-0.42, ly_off=0.1)
    draw_edge(ax1, (8.1, 4.68), (7.1, 4.02))

    draw_edge(ax1, (3.05, 6.26), (4.5, 2.52), "{v ↦ A}", lx_off=-0.42, ly_off=0.1)
    draw_edge(ax1, (6.7, 3.18), (5.3, 2.52))

    draw_edge(ax1, (1.05, 6.26), (2.3, 1.16))
    draw_edge(ax1, (4.9, 1.68), (3.5, 1.16))

    ax1.text(
        5.0,
        0.04,
        "Teza: ∃x [I(x) ∧ ¬R(x)] („Są inteligentni, co nie potrafią czytać”)  •  A = stała Skolema z C3",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#495057",
        style="italic",
    )

    # --- Panel B: Zadanie 3 - 2 niezalezne sciezki dowodu ---
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 7.6)
    ax2.axis("off")
    ax2.set_title(
        "(b) Zadanie 3 (Czy Markus żyje w 2026?): DWA niezależne dowody □",
        fontsize=10.8,
        weight="bold",
        color="#212529",
        pad=8,
    )

    # Common NT in the center top
    draw_node(ax2, 5.0, 6.75, 2.9, 0.82, "NT (wspólne zaprzeczenie tezy)", "Żyje(Markus, 2026)", fc="#fff4e6", ec="#e8590c", lw=2.1)

    # Left path: Eruption 79 AD
    ax2.text(2.3, 5.88, "🌋 Ścieżka 1: Erupcja Wezuwiusza (79 n.e.)", ha="center", fontsize=8.8, weight="bold", color="#c92a2a")
    draw_node(ax2, 2.3, 5.1, 4.1, 0.78, "C6 (aksjomat śmierci)", "¬Zmarł(x,t1) ∨ ¬>=(t2,t1) ∨ ¬Żyje(x,t2)", fc="#fff5f5", ec="#e03131", fs=7.8)
    draw_node(ax2, 2.3, 3.7, 3.6, 0.72, "+ C7: >=(2026, 79)", "¬Zmarł(Markus, 79)", fc="#ffe3e3", ec="#e03131", fs=8.2)
    draw_node(ax2, 2.3, 2.35, 3.6, 0.72, "+ C4: ¬Pomp(x) ∨ Zmarł(x,79)", "¬Pompejańczyk(Markus)", fc="#ffe3e3", ec="#e03131", fs=8.2)
    draw_node(ax2, 2.3, 0.95, 3.3, 0.82, "+ C3: Pompejańczyk(Markus)", "□  (Dowód 1 ✔)", fc="#ebfbee", ec="#2f9e44", tc="#2b8a3e", lw=2.1)

    draw_edge(ax2, (4.2, 6.33), (2.7, 5.51), "{x↦M, t2↦2026}", col="#e03131", lx_off=-0.45, ly_off=0.22)
    draw_edge(ax2, (2.3, 4.69), (2.3, 4.08), "{t1↦79}", col="#e03131", lx_off=0.72)
    draw_edge(ax2, (2.3, 3.32), (2.3, 2.73), "{x↦M}", col="#e03131", lx_off=0.68)
    draw_edge(ax2, (2.3, 1.97), (2.3, 1.38), "", col="#2f9e44")

    # Right path: Lifespan > 150 years
    ax2.text(7.7, 5.88, "⏳ Ścieżka 2: Limit wieku (> 150 lat)", ha="center", fontsize=8.8, weight="bold", color="#1864ab")
    draw_node(ax2, 7.7, 5.1, 4.15, 0.78, "C5 (reguła limitu 150 lat)", "¬Czł(x)∨¬Ur(x,t1)∨¬>(t2−t1,150)∨¬Żyje(x,t2)", fc="#e7f5ff", ec="#1971c2", fs=7.5)
    draw_node(ax2, 7.7, 3.7, 3.8, 0.72, "+ C2: Człowiek(Markus)", "¬Urodzony(M,t1) ∨ ¬>(2026−t1,150)", fc="#d0ebff", ec="#1971c2", fs=7.8)
    draw_node(ax2, 7.7, 2.35, 3.6, 0.72, "+ C1: Urodzony(Markus, 40)", "¬>(2026 − 40, 150)", fc="#d0ebff", ec="#1971c2", fs=8.2)
    draw_node(ax2, 7.7, 0.95, 3.3, 0.82, "+ C8: >(2026 − 40, 150)", "□  (Dowód 2 ✔)", fc="#ebfbee", ec="#2f9e44", tc="#2b8a3e", lw=2.1)

    draw_edge(ax2, (5.8, 6.33), (7.3, 5.51), "{x↦M, t2↦2026}", col="#1971c2", lx_off=0.48, ly_off=0.22)
    draw_edge(ax2, (7.7, 4.69), (7.7, 4.08), "", col="#1971c2")
    draw_edge(ax2, (7.7, 3.32), (7.7, 2.73), "{t1↦40}", col="#1971c2", lx_off=0.72)
    draw_edge(ax2, (7.7, 1.97), (7.7, 1.38), "", col="#2f9e44")

    ax2.text(
        5.0,
        0.04,
        "Oba rozumowania są poprawne i niezależne — w ćwiczeniu poniżej możesz przejść DOWOLNĄ ścieżkę!",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#495057",
        style="italic",
    )

    fig.tight_layout()
    from IPython.display import display
    display(fig)
    plt.close(fig)


# --------------------------------------------------------------------------
# 2. Interaktywny warsztat CNF, Skolemizacji i Tabelek Prawdy (HTML + JS)
# --------------------------------------------------------------------------
_CNF_SANDBOX_HTML = r"""
<style>
.cnfs-card{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#212529;background:#fff;
  border:1px solid #ced4da;border-radius:10px;padding:13px 15px;max-width:1060px;font-size:13.5px;line-height:1.45}
.cnfs-card *{box-sizing:border-box}
.cnfs-card h4{margin:0;font-size:16.5px;color:#212529}
.cnfs-top{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;justify-content:space-between;margin-bottom:8px}
.cnfs-tabs{display:inline-flex;border:1px solid #adb5bd;border-radius:8px;overflow:hidden}
.cnfs-card .cnfs-tabs button{border:none;border-radius:0;background:#f8f9fa;color:#212529;padding:5px 12px;font-size:13px;cursor:pointer}
.cnfs-card .cnfs-tabs button + button{border-left:1px solid #adb5bd}
.cnfs-card .cnfs-tabs button.cnfs-on{background:#343a40;color:#fff;font-weight:700}
.cnfs-card select,.cnfs-card button{font-size:13px;padding:4px 10px;border:1px solid #adb5bd;border-radius:6px;background:#f8f9fa;color:#212529;cursor:pointer}
.cnfs-card select{background:#fff;max-width:100%}
.cnfs-card button:hover:not(:disabled){background:#e9ecef}
.cnfs-card button:disabled{opacity:0.45;cursor:default}
.cnfs-pills{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
.cnfs-card button.cnfs-pill{border-radius:16px;padding:3px 11px;font-size:12.5px;background:#fff}
.cnfs-card button.cnfs-pill.cnfs-active{background:#1971c2;border-color:#1864ab;color:#fff;font-weight:700}
.cnfs-stage{border:1.5px solid #dee2e6;border-left:5px solid #1971c2;border-radius:8px;padding:10px 12px;background:#f8f9fa;margin:8px 0}
.cnfs-formula{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:14.5px;font-weight:700;
  color:#1864ab;background:#fff;border:1px solid #ced4da;border-radius:6px;padding:8px 10px;margin:6px 0;word-break:break-word}
.cnfs-clauses{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.cnfs-clause-chip{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px;font-weight:700;
  background:#ebfbee;color:#2b8a3e;border:1.5px solid #2f9e44;border-radius:6px;padding:4px 9px}
.cnfs-rulebox{font-size:12.8px;color:#343a40;background:#fff9db;border-left:4px solid #f08c00;border-radius:4px;padding:6px 9px;margin-top:6px}
.cnfs-nav{display:flex;gap:8px;align-items:center;margin-top:8px}
.cnfs-tt{width:100%;border-collapse:collapse;font-size:12.8px;background:#fff;margin-top:8px}
.cnfs-tt th,.cnfs-tt td{border:1px solid #ced4da;padding:5px 8px;text-align:center}
.cnfs-tt th{background:#e9ecef;color:#212529;font-weight:700}
.cnfs-tt tr.cnfs-zero{background:#fff5f5;color:#c92a2a;font-weight:700}
.cnfs-tt tr.cnfs-one{background:#ebfbee;color:#2b8a3e}
</style>
<div class="cnfs-card" id="__ROOT__">
  <div class="cnfs-top">
    <h4>🔬 Warsztat konwersji do postaci CNF i Skolemizacji (krok po kroku)</h4>
    <div class="cnfs-tabs">
      <button type="button" data-tab="steps" class="cnfs-on">🪜 Algorytm CNF (krok po kroku)</button>
      <button type="button" data-tab="tt">📊 Tabelki prawdy (⇒, ⇔, ⊻)</button>
    </div>
  </div>
  <div class="cnfs-pane-steps">
    <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:6px">
      <label style="font-weight:600">Wybierz formułę z listy lab4.pdf:
        <select class="cnfs-sel"></select>
      </label>
    </div>
    <div class="cnfs-pills"></div>
    <div class="cnfs-stage"></div>
    <div class="cnfs-nav">
      <button type="button" class="cnfs-prev">◀ Poprzedni krok</button>
      <button type="button" class="cnfs-next">Następny krok ▶</button>
      <span class="cnfs-counter" style="font-size:12.5px;color:#495057;margin-left:auto"></span>
    </div>
  </div>
  <div class="cnfs-pane-tt" style="display:none">
    <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:6px">
      <label style="font-weight:600">Wybierz schemat zdaniowy:
        <select class="cnfs-tt-sel"></select>
      </label>
    </div>
    <div class="cnfs-tt-body"></div>
  </div>
</div>
<script>(function(){
  var root = document.getElementById("__ROOT__");
  if (!root) return;
  function $(q){ return root.querySelector(q); }

  var EXAMPLES = [
    {
      label: "Zad. 1 (5): ∀x Rzymianin(x) ⇒ [Lojalny(x, Cezar) ⊻ Nienawidzi(x, Cezar)]  — XOR ⊻!",
      src: "„Wszyscy Rzymianie albo byli lojalni wobec Cezara, albo go nienawidzili.”",
      steps: [
        { tag: "0. Formuła FOPL", formula: "∀x  Rzymianin(x) ⇒ [Lojalny(x, Cezar) ⊻ Nienawidzi(x, Cezar)]",
          rule: "Start: mamy implikację (⇒) oraz alternatywę rozłączną XOR (⊻). W CNF wolno używać wyłącznie spójników ¬, ∨ oraz ∧." },
        { tag: "1. Eliminacja ⊻ (XOR)", formula: "∀x  Rzymianin(x) ⇒ [(Lojalny(x, Cezar) ∨ Nienawidzi(x, Cezar)) ∧ (¬Lojalny(x, Cezar) ∨ ¬Nienawidzi(x, Cezar))]",
          rule: "Prawo dla XOR: Q ⊻ R ≡ (Q ∨ R) ∧ (¬Q ∨ ¬R) — co najmniej jedno prawdziwe ORAZ nie oba naraz!" },
        { tag: "2. Eliminacja ⇒", formula: "∀x  ¬Rzymianin(x) ∨ [(Lojalny(x, Cezar) ∨ Nienawidzi(x, Cezar)) ∧ (¬Lojalny(x, Cezar) ∨ ¬Nienawidzi(x, Cezar))]",
          rule: "Prawo eliminacji implikacji: P ⇒ A ≡ ¬P ∨ A." },
        { tag: "3. Rozdzielność ∨ wzgl. ∧", formula: "∀x  [¬Rzymianin(x) ∨ Lojalny(x, Cezar) ∨ Nienawidzi(x, Cezar)] ∧ [¬Rzymianin(x) ∨ ¬Lojalny(x, Cezar) ∨ ¬Nienawidzi(x, Cezar)]",
          rule: "Rozdzielność: A ∨ (B ∧ C) ≡ (A ∨ B) ∧ (A ∨ C). Z jednej formuły powstają DWIE klauzule!" },
        { tag: "4. Usunięcie ∀ i rozbicie na klauzule", formula: "5a: ¬Rzymianin(x) ∨ Lojalny(x, Cezar) ∨ Nienawidzi(x, Cezar)   ∧   5b: ¬Rzymianin(x) ∨ ¬Lojalny(x, Cezar) ∨ ¬Nienawidzi(x, Cezar)",
          rule: "Kwantyfikator ogólny ∀x jest domyślny dla każdej klauzuli, a koniunkcję ∧ rozbijamy na osobne klauzule bazy wiedzy.",
          clauses: ["5a: ¬Rzymianin(x) ∨ Lojalny(x, Cezar) ∨ Nienawidzi(x, Cezar)", "5b: ¬Rzymianin(x) ∨ ¬Lojalny(x, Cezar) ∨ ¬Nienawidzi(x, Cezar)"] }
      ]
    },
    {
      label: "Zad. 1 (6): ∀x ∃y Lojalny(x, y)  — funkcja Skolema fy(x)!",
      src: "„Każdy jest lojalny wobec kogoś.”",
      steps: [
        { tag: "0. Formuła FOPL", formula: "∀x ∃y  Lojalny(x, y)",
          rule: "Formuła zawiera kwantyfikator egzystencjalny ∃y stojący W ZASIĘGU kwantyfikatora ogólnego ∀x — osoba y może być inna dla każdego x!" },
        { tag: "1. Skolemizacja ∃y", formula: "∀x  Lojalny(x, fy(x))",
          rule: "Ponieważ ∃y zależy od zmiennej x (poprzedza go ∀x), zastępujemy y jednoargumentową funkcją Skolema fy(x) (zwracającą „tego kogoś, komu ufa x”). Uwaga: Twierdzenie Skolema gwarantuje zachowanie spełnialności!" },
        { tag: "2. Klauzula CNF (usunięcie ∀)", formula: "Lojalny(x, fy(x))",
          rule: "Po usunięciu domyślnego ∀x dostajemy pojedynczą klauzulę jednoliterałową z termem funkcyjnym fy(x).",
          clauses: ["6: Lojalny(x, fy(x))"] }
      ]
    },
    {
      label: "Zad. 1 (7): ∀x ∀y [Ludzie(x) ∧ Władca(y) ∧ Pdz(x, y)] ⇒ ¬Lojalny(x, y)",
      src: "„Ludzie próbują dokonać zamachu tylko na tych władców, wobec których nie są lojalni.”",
      steps: [
        { tag: "0. Formuła FOPL", formula: "∀x ∀y  [Ludzie(x) ∧ Władca(y) ∧ Pdz(x, y)] ⇒ ¬Lojalny(x, y)",
          rule: "Poprzednikiem implikacji jest koniunkcja trzech warunków." },
        { tag: "1. Eliminacja ⇒", formula: "∀x ∀y  ¬[Ludzie(x) ∧ Władca(y) ∧ Pdz(x, y)] ∨ ¬Lojalny(x, y)",
          rule: "Zastępujemy A ⇒ B przez ¬A ∨ B." },
        { tag: "2. Prawo De Morgana", formula: "∀x ∀y  ¬Ludzie(x) ∨ ¬Władca(y) ∨ ¬Pdz(x, y) ∨ ¬Lojalny(x, y)",
          rule: "Wciągamy negację do środka nawiasu: ¬(A ∧ B ∧ C) ≡ ¬A ∨ ¬B ∨ ¬C." },
        { tag: "3. Klauzula CNF", formula: "¬Ludzie(x) ∨ ¬Władca(y) ∨ ¬Pdz(x, y) ∨ ¬Lojalny(x, y)",
          rule: "Wszystkie spójniki to już wyłącznie alternatywy literałów! Usuwamy domyślne ∀x ∀y.",
          clauses: ["7: ¬Ludzie(x) ∨ ¬Władca(y) ∨ ¬Pdz(x, y) ∨ ¬Lojalny(x, y)"] }
      ]
    },
    {
      label: "Zad. 1 (9): ∀x Ludzie(x) ⇔ Człowiek(x)  — rozbicie równoważności ⇔",
      src: "Brakujący aksjomat łączący predykaty Ludzie/1 i Człowiek/1.",
      steps: [
        { tag: "0. Formuła FOPL", formula: "∀x  [Ludzie(x) ⇔ Człowiek(x)]",
          rule: "Równoważność (⇔) to koniunkcja dwóch implikacji w obie strony." },
        { tag: "1. Eliminacja ⇔", formula: "∀x  [(Ludzie(x) ⇒ Człowiek(x)) ∧ (Człowiek(x) ⇒ Ludzie(x))]",
          rule: "P ⇔ Q ≡ (P ⇒ Q) ∧ (Q ⇒ P)." },
        { tag: "2. Eliminacja ⇒", formula: "∀x  [(¬Ludzie(x) ∨ Człowiek(x)) ∧ (¬Człowiek(x) ∨ Ludzie(x))]",
          rule: "Każdą implikację zamieniamy na ¬A ∨ B." },
        { tag: "3. Klauzule CNF", formula: "9a: ¬Ludzie(x) ∨ Człowiek(x)   ∧   9b: Ludzie(x) ∨ ¬Człowiek(x)",
          rule: "Rozbijamy koniunkcję na dwie osobne klauzule i opuszczamy domyślne ∀x.",
          clauses: ["9a: ¬Ludzie(x) ∨ Człowiek(x)", "9b: Ludzie(x) ∨ ¬Człowiek(x)"] }
      ]
    },
    {
      label: "Zad. 2 (4): ∀x ∀y [Je(x, y) ∧ ¬Zabija(y, x)] ⇒ Pożywienie(y)  — podwójna negacja!",
      src: "„Cokolwiek, co ktokolwiek je i go nie zabija, jest pożywieniem.”",
      steps: [
        { tag: "0. Formuła FOPL", formula: "∀x ∀y  [Je(x, y) ∧ ¬Zabija(y, x)] ⇒ Pożywienie(y)",
          rule: "Uwaga na kolejność argumentów: x je y, a y nie zabija x! Zobaczmy, co stanie się z ¬Zabija(y, x)." },
        { tag: "1. Eliminacja ⇒", formula: "∀x ∀y  ¬[Je(x, y) ∧ ¬Zabija(y, x)] ∨ Pożywienie(y)",
          rule: "Zastępujemy A ⇒ B przez ¬A ∨ B." },
        { tag: "2. Prawo De Morgana", formula: "∀x ∀y  ¬Je(x, y) ∨ ¬¬Zabija(y, x) ∨ Pożywienie(y)",
          rule: "¬(A ∧ B) ≡ ¬A ∨ ¬B — przed Zabija(y, x) pojawiają się dwie negacje!" },
        { tag: "3. Eliminacja podwójnej negacji i CNF", formula: "¬Je(x, y) ∨ Zabija(y, x) ∨ Pożywienie(y)",
          rule: "¬¬Q ≡ Q! Literał Zabija(y, x) staje się DODATNI — właśnie dlatego później zredukuje się z ¬Zabija(S, Adam)!",
          clauses: ["4: ¬Je(x, y) ∨ Zabija(y, x) ∨ Pożywienie(y)"] }
      ]
    },
    {
      label: "Zad. 2 (NT): ¬[∀x Orzeszki(x) ⇒ Lubi(Jan, x)]  — Negacja Tezy + stała Skolema S!",
      src: "Zaprzeczenie tezy T = „Jan lubi orzeszki” (∀x Orzeszki(x) ⇒ Lubi(Jan, x)).",
      steps: [
        { tag: "0. Zaprzeczenie Tezy (NT)", formula: "¬[∀x  (Orzeszki(x) ⇒ Lubi(Jan, x))]",
          rule: "W dowodzie nie wprost negujemy całą tezę T i dodajemy NT do bazy wiedzy, aby wyprowadzić sprzeczność □." },
        { tag: "1. Eliminacja ⇒ wewnątrz", formula: "¬[∀x  (¬Orzeszki(x) ∨ Lubi(Jan, x))]",
          rule: "Zamieniamy implikację na alternatywę." },
        { tag: "2. De Morgan dla ∀x", formula: "∃x  ¬[¬Orzeszki(x) ∨ Lubi(Jan, x)]",
          rule: "¬∀x Φ(x) ≡ ∃x ¬Φ(x) — negacja zamienia kwantyfikator ogólny na egzystencjalny!" },
        { tag: "3. De Morgan dla ∨ i ¬¬", formula: "∃x  [Orzeszki(x) ∧ ¬Lubi(Jan, x)]",
          rule: "¬(¬A ∨ B) ≡ A ∧ ¬B. Intuicyjnie: „Istnieje jakiś konkretny orzeszek x, którego Jan NIE lubi!”" },
        { tag: "4. Skolemizacja (stała S!) i rozbicie", formula: "NTa: Orzeszki(S)   ∧   NTb: ¬Lubi(Jan, S)",
          rule: "Przed ∃x nie stoi żaden kwantyfikator ∀ — więc wprowadzamy STAŁĄ Skolema S (konkretny „kontrprzykładowy orzeszek”). Koniunkcję rozbijamy na 2 klauzule!",
          clauses: ["NTa: Orzeszki(S)", "NTb: ¬Lubi(Jan, S)"] }
      ]
    },
    {
      label: "Zad. 3 (4'): ∀x ∀t1 ∀t2 [Człowiek(x) ∧ Urodzony(x, t1) ∧ >(t2−t1, 150)] ⇒ ¬Żyje(x, t2)",
      src: "„Do tej pory żaden z ludzi nie żył dłużej niż 150 lat.”",
      steps: [
        { tag: "0. Formuła FOPL", formula: "∀x ∀t1 ∀t2  [Człowiek(x) ∧ Urodzony(x, t1) ∧ >(t2 − t1, 150)] ⇒ ¬Żyje(x, t2)",
          rule: "Zapisujemy relację arytmetyczną jako predykat >(t2 − t1, 150), gdzie t2 − t1 jest termem funkcyjnym." },
        { tag: "1. Eliminacja ⇒", formula: "∀x ∀t1 ∀t2  ¬[Człowiek(x) ∧ Urodzony(x, t1) ∧ >(t2 − t1, 150)] ∨ ¬Żyje(x, t2)",
          rule: "A ⇒ B ≡ ¬A ∨ B." },
        { tag: "2. Prawo De Morgana i klauzula CNF", formula: "¬Człowiek(x) ∨ ¬Urodzony(x, t1) ∨ ¬>(t2 − t1, 150) ∨ ¬Żyje(x, t2)",
          rule: "Wciągamy negację do koniunkcji i usuwamy domyślne ∀x ∀t1 ∀t2.",
          clauses: ["5: ¬Człowiek(x) ∨ ¬Urodzony(x, t1) ∨ ¬>(t2 − t1, 150) ∨ ¬Żyje(x, t2)"] }
      ]
    }
  ];

  var TTS = [
    {
      label: "Implikacja:  P ⇒ Q  ≡  ¬P ∨ Q",
      vars: ["P", "Q"],
      exprName: "P ⇒ Q",
      cnf: "¬P ∨ Q",
      fn: function(v){ return (!v[0] || v[1]) ? 1 : 0; },
      note: "Tylko jeden wiersz daje 0 (gdy P=1 i Q=0). Aby wyeliminować ten wiersz, budujemy klauzulę (¬P ∨ Q)."
    },
    {
      label: "Równoważność:  P ⇔ Q  ≡  (¬P ∨ Q) ∧ (P ∨ ¬Q)",
      vars: ["P", "Q"],
      exprName: "P ⇔ Q",
      cnf: "(¬P ∨ Q) ∧ (P ∨ ¬Q)",
      fn: function(v){ return (v[0] === v[1]) ? 1 : 0; },
      note: "Dwa wiersze dają 0: (P=1, Q=0) daje klauzulę (¬P ∨ Q), a (P=0, Q=1) daje klauzulę (P ∨ ¬Q)."
    },
    {
      label: "Implikacja z XOR (Zad. 1, zd. 5):  P ⇒ (Q ⊻ R)  ≡  (¬P ∨ Q ∨ R) ∧ (¬P ∨ ¬Q ∨ ¬R)",
      vars: ["P", "Q", "R"],
      exprName: "P ⇒ (Q ⊻ R)",
      cnf: "(¬P ∨ Q ∨ R) ∧ (¬P ∨ ¬Q ∨ ¬R)",
      fn: function(v){ var x = (v[1] !== v[2]) ? 1 : 0; return (!v[0] || x) ? 1 : 0; },
      note: "Dokładnie DWA wiersze dają 0: (1,0,0) → klauzula (¬P ∨ Q ∨ R) oraz (1,1,1) → klauzula (¬P ∨ ¬Q ∨ ¬R)! Tak właśnie powstają klauzule 5a i 5b w Zadaniu 1."
    },
    {
      label: "Koniunkcja z negacją w poprzedniku (Zad. 2, zd. 4):  (P ∧ ¬Q) ⇒ R  ≡  ¬P ∨ Q ∨ R",
      vars: ["P", "Q", "R"],
      exprName: "(P ∧ ¬Q) ⇒ R",
      cnf: "¬P ∨ Q ∨ R",
      fn: function(v){ return (!(v[0] && !v[1]) || v[2]) ? 1 : 0; },
      note: "Tylko jeden wiersz daje 0: (P=1, Q=0, R=0) → klauzula (¬P ∨ Q ∨ R). Stąd w Zadaniu 2 literał Zabija(y, x) jest dodatni!"
    }
  ];

  var curEx = 0, curStep = 0;
  var sel = $(".cnfs-sel");
  EXAMPLES.forEach(function(e, i){
    var o = document.createElement("option"); o.value = i; o.textContent = e.label; sel.appendChild(o);
  });
  var ttSel = $(".cnfs-tt-sel");
  TTS.forEach(function(t, i){
    var o = document.createElement("option"); o.value = i; o.textContent = t.label; ttSel.appendChild(o);
  });

  function renderSteps(){
    var ex = EXAMPLES[curEx];
    if (curStep >= ex.steps.length) curStep = ex.steps.length - 1;
    var pills = $(".cnfs-pills");
    pills.innerHTML = "";
    ex.steps.forEach(function(st, idx){
      var b = document.createElement("button");
      b.type = "button";
      b.className = "cnfs-pill" + (idx === curStep ? " cnfs-active" : "");
      b.textContent = st.tag;
      b.addEventListener("click", function(){ curStep = idx; renderSteps(); });
      pills.appendChild(b);
    });
    var st = ex.steps[curStep];
    var h = "<div style='font-size:12.5px;color:#495057;margin-bottom:4px'><b>Zdanie źródłowe:</b> " + ex.src + "</div>";
    h += "<div class='cnfs-formula'>" + st.formula + "</div>";
    if (st.clauses){
      h += "<div style='font-size:12.5px;font-weight:700;color:#2b8a3e;margin-top:6px'>✔ Wynikowe klauzule CNF:</div>";
      h += "<div class='cnfs-clauses'>" + st.clauses.map(function(c){ return "<span class='cnfs-clause-chip'>" + c + "</span>"; }).join("") + "</div>";
    }
    h += "<div class='cnfs-rulebox'><b>Zastosowana reguła:</b> " + st.rule + "</div>";
    $(".cnfs-stage").innerHTML = h;
    $(".cnfs-prev").disabled = (curStep === 0);
    $(".cnfs-next").disabled = (curStep === ex.steps.length - 1);
    $(".cnfs-counter").textContent = "Krok " + (curStep + 1) + " / " + ex.steps.length;
  }

  function renderTT(){
    var t = TTS[parseInt(ttSel.value, 10) || 0];
    var n = t.vars.length;
    var rows = 1 << n;
    var h = "<div style='font-size:13px;margin-bottom:6px'>Konstrukcja CNF z tabelki prawdy: bierzemy <b>czerwone wiersze (wartość 0)</b> i dla każdego tworzymy klauzulę eliminującą (gdzie <code>1 → ¬X</code>, a <code>0 → X</code>).</div>";
    h += "<table class='cnfs-tt'><thead><tr>" + t.vars.map(function(v){ return "<th>" + v + "</th>"; }).join("") +
      "<th>" + t.exprName + "</th><th>Klauzula eliminująca wiersz (gdy 0)</th></tr></thead><tbody>";
    for (var m = 0; m < rows; m++){
      var vals = [];
      for (var k = n - 1; k >= 0; k--) vals.push((m >> k) & 1);
      var res = t.fn(vals);
      var cls = res === 0 ? "cnfs-zero" : "cnfs-one";
      var elim = res === 0
        ? "(" + vals.map(function(val, idx){ return (val === 1 ? "¬" : "") + t.vars[idx]; }).join(" ∨ ") + ")"
        : "— (wiersz prawdziwy)";
      h += "<tr class='" + cls + "'>" + vals.map(function(val){ return "<td>" + val + "</td>"; }).join("") +
        "<td><b>" + res + "</b></td><td><code>" + elim + "</code></td></tr>";
    }
    h += "</tbody></table>";
    h += "<div class='cnfs-rulebox'><b>Postać CNF:</b> <code>" + t.exprName + " ≡ " + t.cnf + "</code><br>" + t.note + "</div>";
    $(".cnfs-tt-body").innerHTML = h;
  }

  sel.addEventListener("change", function(){ curEx = parseInt(sel.value, 10) || 0; curStep = 0; renderSteps(); });
  $(".cnfs-prev").addEventListener("click", function(){ if (curStep > 0){ curStep--; renderSteps(); } });
  $(".cnfs-next").addEventListener("click", function(){ if (curStep < EXAMPLES[curEx].steps.length - 1){ curStep++; renderSteps(); } });
  ttSel.addEventListener("change", renderTT);

  root.querySelectorAll(".cnfs-tabs button").forEach(function(b){
    b.addEventListener("click", function(){
      var tab = b.getAttribute("data-tab");
      root.querySelectorAll(".cnfs-tabs button").forEach(function(x){ x.classList.toggle("cnfs-on", x === b); });
      $(".cnfs-pane-steps").style.display = tab === "steps" ? "" : "none";
      $(".cnfs-pane-tt").style.display = tab === "tt" ? "" : "none";
    });
  });

  renderSteps();
  renderTT();
})();</script>
"""


def build_cnf_sandbox_html() -> str:
    """Buduje samodzielny widget HTML/JS z warsztatem konwersji do CNF i tabelkami prawdy."""
    root = "cnfs-" + uuid.uuid4().hex[:10]
    return _CNF_SANDBOX_HTML.replace("__ROOT__", root)


def cnf_converter_sandbox():
    """Wyswietla interaktywny warsztat przekształcania formuł FOPL do CNF + tabelki prawdy."""
    from IPython.display import HTML, display
    display(HTML(build_cnf_sandbox_html()))


# --------------------------------------------------------------------------
# 3. Silnik FOPL (parser, unifikacja MGU, rezolucja) + 3 zadania z lab4.pdf
#    (wersje bazowe + izomorficzne swiaty parametryzowane ziarnem seed)
# --------------------------------------------------------------------------
_RES_LOGIC_JS = r"""
  // Deterministyczny PRNG (Mulberry32)
  function mulberry32(seed) {
    var a = (seed >>> 0) || 1;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function pick(rng, arr) { return arr[Math.floor(rng() * arr.length)]; }
  function shuffle(rng, arr) {
    var a = arr.slice();
    for (var i = a.length - 1; i > 0; i--) {
      var j = Math.floor(rng() * (i + 1));
      var tmp = a[i]; a[i] = a[j]; a[j] = tmp;
    }
    return a;
  }
  function escHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  // =========================================================================
  // Prawdziwy silnik FOPL: parser termow/literalow, unifikacja MGU, rezolucja
  // =========================================================================
  function splitTopLevel(str, sep) {
    var out = [], depth = 0, cur = "";
    for (var i = 0; i < str.length; i++) {
      var ch = str[i];
      if (ch === "(") depth++;
      else if (ch === ")") depth--;
      if (depth === 0 && ch === sep) {
        out.push(cur.trim());
        cur = "";
      } else {
        cur += ch;
      }
    }
    if (cur.trim().length > 0) out.push(cur.trim());
    return out;
  }

  function isVarName(name) {
    return /^[a-z][a-zA-Z0-9_]*$/.test(name);
  }

  function parseTerm(raw) {
    var s = raw.trim();
    // Infiksowe odejmowanie na najwyzszym poziomie: np. "t2 − t1" lub "2026 - 40"
    var depth = 0;
    for (var i = s.length - 1; i >= 0; i--) {
      var ch = s[i];
      if (ch === ")") depth++;
      else if (ch === "(") depth--;
      else if (depth === 0 && (ch === "−" || ch === "-") && i > 0) {
        var left = s.slice(0, i).trim();
        var right = s.slice(i + 1).trim();
        if (left && right) {
          return { kind: "fn", name: "sub", args: [parseTerm(left), parseTerm(right)] };
        }
      }
    }
    var p = s.indexOf("(");
    if (p > 0 && s[s.length - 1] === ")") {
      var fname = s.slice(0, p).trim();
      var inner = s.slice(p + 1, -1).trim();
      var args = inner ? splitTopLevel(inner, ",").map(parseTerm) : [];
      return { kind: "fn", name: fname, args: args };
    }
    if (isVarName(s)) return { kind: "var", name: s };
    return { kind: "const", name: s };
  }

  function formatTerm(t) {
    if (t.kind === "var" || t.kind === "const") return t.name;
    if (t.name === "sub" && t.args.length === 2) {
      return formatTerm(t.args[0]) + " − " + formatTerm(t.args[1]);
    }
    return t.name + "(" + t.args.map(formatTerm).join(", ") + ")";
  }

  function parseLiteral(raw) {
    var s = raw.trim();
    var neg = false;
    while (s.charAt(0) === "¬" || s.charAt(0) === "~") {
      neg = !neg;
      s = s.slice(1).trim();
    }
    var p = s.indexOf("(");
    if (p > 0 && s[s.length - 1] === ")") {
      var pred = s.slice(0, p).trim();
      var inner = s.slice(p + 1, -1).trim();
      var args = inner ? splitTopLevel(inner, ",").map(parseTerm) : [];
      return { neg: neg, pred: pred, args: args };
    }
    return { neg: neg, pred: s, args: [] };
  }

  function formatLiteral(lit) {
    var base = lit.args.length ? lit.pred + "(" + lit.args.map(formatTerm).join(", ") + ")" : lit.pred;
    return (lit.neg ? "¬" : "") + base;
  }

  function parseClause(str) {
    var s = str.trim();
    if (!s || s === "□" || s === "NIL") return [];
    return splitTopLevel(s, "∨").map(parseLiteral);
  }

  function formatClause(lits) {
    if (!lits || lits.length === 0) return "□";
    return lits.map(formatLiteral).join(" ∨ ");
  }

  function termVars(t, set) {
    if (t.kind === "var") set[t.name] = true;
    else if (t.kind === "fn") t.args.forEach(function(a){ termVars(a, set); });
  }

  function renameTerm(t, suffix) {
    if (t.kind === "var") return { kind: "var", name: t.name + suffix };
    if (t.kind === "fn") return { kind: "fn", name: t.name, args: t.args.map(function(a){ return renameTerm(a, suffix); }) };
    return { kind: "const", name: t.name };
  }

  function renameClause(lits, suffix) {
    return lits.map(function(l){
      return { neg: l.neg, pred: l.pred, args: l.args.map(function(a){ return renameTerm(a, suffix); }) };
    });
  }

  function applySubstTerm(t, subst) {
    if (t.kind === "var") {
      if (Object.prototype.hasOwnProperty.call(subst, t.name)) {
        return applySubstTerm(subst[t.name], subst);
      }
      return t;
    }
    if (t.kind === "fn") {
      return { kind: "fn", name: t.name, args: t.args.map(function(a){ return applySubstTerm(a, subst); }) };
    }
    return t;
  }

  function applySubstLit(l, subst) {
    return { neg: l.neg, pred: l.pred, args: l.args.map(function(a){ return applySubstTerm(a, subst); }) };
  }

  function occurs(vname, t, subst) {
    var tt = applySubstTerm(t, subst);
    if (tt.kind === "var") return tt.name === vname;
    if (tt.kind === "fn") {
      for (var i = 0; i < tt.args.length; i++) if (occurs(vname, tt.args[i], subst)) return true;
    }
    return false;
  }

  function unifyTerm(t1, t2, subst) {
    var a = applySubstTerm(t1, subst);
    var b = applySubstTerm(t2, subst);
    if (a.kind === "var" && b.kind === "var" && a.name === b.name) return subst;
    if (a.kind === "var") {
      if (occurs(a.name, b, subst)) return null;
      subst[a.name] = b;
      return subst;
    }
    if (b.kind === "var") {
      if (occurs(b.name, a, subst)) return null;
      subst[b.name] = a;
      return subst;
    }
    if (a.kind === "const" && b.kind === "const") {
      return a.name === b.name ? subst : null;
    }
    if (a.kind === "fn" && b.kind === "fn" && a.name === b.name && a.args.length === b.args.length) {
      for (var i = 0; i < a.args.length; i++) {
        subst = unifyTerm(a.args[i], b.args[i], subst);
        if (!subst) return null;
      }
      return subst;
    }
    return null;
  }

  function unifyAtoms(l1, l2) {
    if (l1.pred !== l2.pred || l1.args.length !== l2.args.length) return null;
    var subst = {};
    for (var i = 0; i < l1.args.length; i++) {
      subst = unifyTerm(l1.args[i], l2.args[i], subst);
      if (!subst) return null;
    }
    return subst;
  }

  function stripSuffix(name) {
    return name.replace(/_(L|R)$/, "");
  }

  // Czytelne nazwy zmiennych w nowej rezolwencie (usuwa _L / _R bez kolizji)
  function cleanClauseVars(lits) {
    var used = {}, mapping = {};
    function visit(t) {
      if (t.kind === "var") {
        if (!mapping[t.name]) {
          var base = stripSuffix(t.name);
          var cand = base, idx = 1;
          while (used[cand]) { cand = base + idx; idx++; }
          used[cand] = true;
          mapping[t.name] = { kind: "var", name: cand };
        }
      } else if (t.kind === "fn") {
        t.args.forEach(visit);
      }
    }
    lits.forEach(function(l){ l.args.forEach(visit); });
    return lits.map(function(l){ return applySubstLit(l, mapping); });
  }

  function dedupeAndCheckTautology(lits) {
    var seen = {}, out = [], pos = {}, neg = {};
    for (var i = 0; i < lits.length; i++) {
      var l = lits[i];
      var key = formatLiteral(l);
      var atomKey = formatLiteral({ neg: false, pred: l.pred, args: l.args });
      if (l.neg) neg[atomKey] = true; else pos[atomKey] = true;
      if (!seen[key]) { seen[key] = true; out.push(l); }
    }
    var taut = false;
    Object.keys(pos).forEach(function(k){ if (neg[k]) taut = true; });
    return { lits: out, isTautology: taut };
  }

  function formatSubstForDisplay(subst) {
    var parts = [];
    Object.keys(subst).forEach(function(k){
      var val = applySubstTerm(subst[k], subst);
      var lhs = stripSuffix(k);
      var rhs = formatTerm({
        kind: val.kind,
        name: val.kind === "var" ? stripSuffix(val.name) : val.name,
        args: val.args ? val.args.map(function rec(a){
          if (a.kind === "var") return { kind: "var", name: stripSuffix(a.name) };
          if (a.kind === "fn") return { kind: "fn", name: a.name, args: a.args.map(rec) };
          return a;
        }) : undefined
      });
      if (lhs !== rhs) parts.push(lhs + " ↦ " + rhs);
    });
    return parts.length ? "{" + parts.join(", ") + "}" : "∅";
  }

  function canonicalClauseKey(lits) {
    if (!lits.length) return "□";
    // Kanonizuj zmienne po kolejnosci wystapienia + posortuj literaly
    var sorted = lits.map(formatLiteral).sort();
    return sorted.join(" ∨ ");
  }

  // Zwraca wszystkie mozliwe rezolwenty pary klauzul c1, c2
  function resolveClauses(c1Lits, c2Lits) {
    var a1 = renameClause(c1Lits, "_L");
    var a2 = renameClause(c2Lits, "_R");
    var results = [];
    for (var i = 0; i < a1.length; i++) {
      for (var j = 0; j < a2.length; j++) {
        if (a1[i].neg === a2[j].neg) continue;
        var mgu = unifyAtoms(a1[i], a2[j]);
        if (!mgu) continue;
        var rest = [];
        for (var p = 0; p < a1.length; p++) if (p !== i) rest.push(applySubstLit(a1[p], mgu));
        for (var q = 0; q < a2.length; q++) if (q !== j) rest.push(applySubstLit(a2[q], mgu));
        var cleaned = cleanClauseVars(rest);
        var dc = dedupeAndCheckTautology(cleaned);
        results.push({
          lits: dc.lits,
          isTautology: dc.isTautology,
          mguText: formatSubstForDisplay(mgu),
          lit1: formatLiteral(c1Lits[i]),
          lit2: formatLiteral(c2Lits[j])
        });
      }
    }
    return results;
  }

  // =========================================================================
  // Generatory 3 rodzin zadan (bazowe z lab4.pdf + izomorficzne swiaty z seed)
  // =========================================================================

  // --- RODZINA 1: Zamach i lojalnosc (baza: Zadanie 1 - Markus i Cezar) ---
  var SKINS_T1 = [
    {
      isBase: true,
      worldName: "Rzym i Pompeje (wersja bazowa z lab4.pdf)",
      hero: "Markus", ruler: "Cezar",
      pMan: "Człowiek", pPeople: "Ludzie", pSub: "Pompejańczyk", pGroup: "Rzymianin",
      pRuler: "Władca", pLoyal: "Lojalny", pHate: "Nienawidzi", pAct: "Pdz",
      s1: "Markus był człowiekiem.",
      s2: "Markus był pompejańczykiem (obywatelem Pompejów).",
      s3: "Wszyscy pompejańczycy byli Rzymianami.",
      s4: "Cezar był władcą.",
      s5: "Wszyscy Rzymianie albo byli lojalni wobec Cezara, albo go nienawidzili.",
      s6: "Każdy jest lojalny wobec kogoś.",
      s7: "Ludzie próbują dokonać zamachu tylko na tych władców, wobec których nie są lojalni.",
      s8: "Markus próbował dokonać zamachu na Cezara.",
      qText: "Czy Markus był lojalny wobec Cezara? (Teza do udowodnienia: Markus NIE był lojalny wobec Cezara.)",
      s9Desc: "Każdy człowiek należy do ludzi (i odwrotnie) — łączy predykaty Człowiek/1 oraz Ludzie/1."
    },
    {
      worldName: "Starożytne Ateny (wariant izomorficzny)",
      hero: "Kleon", ruler: "Perykles",
      pMan: "Obywatel", pPeople: "Ludzie", pSub: "Ateńczyk", pGroup: "Grek",
      pRuler: "Archont", pLoyal: "Lojalny", pHate: "Nienawidzi", pAct: "Pdz",
      s1: "Kleon był obywatelem.",
      s2: "Kleon był Ateńczykiem.",
      s3: "Wszyscy Ateńczycy byli Grekami.",
      s4: "Perykles był archontem.",
      s5: "Wszyscy Grecy albo byli lojalni wobec Peryklesa, albo go nienawidzili.",
      s6: "Każdy jest lojalny wobec kogoś.",
      s7: "Ludzie próbują dokonać zamachu tylko na tych archontów, wobec których nie są lojalni.",
      s8: "Kleon próbował dokonać zamachu na Peryklesa.",
      qText: "Czy Kleon był lojalny wobec Peryklesa? (Teza: Kleon NIE był lojalny wobec Peryklesa.)",
      s9Desc: "Każdy obywatel jest człowiekiem (i odwrotnie) — łączy predykaty Obywatel/1 oraz Ludzie/1."
    },
    {
      worldName: "Gwiezdny Senat (wariant izomorficzny)",
      hero: "Kael", ruler: "Vader",
      pMan: "Istota", pPeople: "Osoba", pSub: "Pilot", pGroup: "Korsarz",
      pRuler: "Imperator", pLoyal: "Wierny", pHate: "Gardzi", pAct: "Atakuje",
      s1: "Kael jest istotą.",
      s2: "Kael jest pilotem.",
      s3: "Wszyscy piloci są korsarzami.",
      s4: "Vader jest imperatorem.",
      s5: "Wszyscy korsarze albo są wierni Vaderowi, albo nim gardzą.",
      s6: "Każdy jest komuś wierny.",
      s7: "Osoby atakują tylko tych imperatorów, którym nie są wierne.",
      s8: "Kael atakuje Vadera.",
      qText: "Czy Kael jest wierny Vaderowi? (Teza: Kael NIE jest wierny Vaderowi.)",
      s9Desc: "Każda istota jest osobą (i odwrotnie) — łączy predykaty Istota/1 oraz Osoba/1."
    },
    {
      worldName: "Królewska Gwardia (wariant izomorficzny)",
      hero: "Brutus", ruler: "Artur",
      pMan: "Człowiek", pPeople: "Poddany", pSub: "Gwardzista", pGroup: "Rycerz",
      pRuler: "Król", pLoyal: "Oddany", pHate: "Nienawidzi", pAct: "Spiskuje",
      s1: "Brutus był człowiekiem.",
      s2: "Brutus był gwardzistą.",
      s3: "Wszyscy gwardziści byli rycerzami.",
      s4: "Artur był królem.",
      s5: "Wszyscy rycerze albo byli oddani Arturowi, albo go nienawidzili.",
      s6: "Każdy jest komuś oddany.",
      s7: "Poddani spiskują tylko przeciw tym królom, którym nie są oddani.",
      s8: "Brutus spiskował przeciw Arturowi.",
      qText: "Czy Brutus był oddany Arturowi? (Teza: Brutus NIE był oddany Arturowi.)",
      s9Desc: "Każdy człowiek jest poddanym (i odwrotnie) — łączy predykaty Człowiek/1 oraz Poddany/1."
    },
    {
      worldName: "Neonowy Korporacjonizm (wariant izomorficzny)",
      hero: "Nero", ruler: "Ares",
      pMan: "Agent", pPeople: "Jednostka", pSub: "Haker", pGroup: "Buntownik",
      pRuler: "Dyrektor", pLoyal: "Lojalny", pHate: "Zwalcza", pAct: "Sabotuje",
      s1: "Nero jest agentem.",
      s2: "Nero jest hakerem.",
      s3: "Wszyscy hakerzy są buntownikami.",
      s4: "Ares jest dyrektorem.",
      s5: "Wszyscy buntownicy albo są lojalni wobec Aresa, albo go zwalczają.",
      s6: "Każdy jest lojalny wobec kogoś.",
      s7: "Jednostki sabotują tylko tych dyrektorów, wobec których nie są lojalne.",
      s8: "Nero sabotuje Aresa.",
      qText: "Czy Nero jest lojalny wobec Aresa? (Teza: Nero NIE jest lojalny wobec Aresa.)",
      s9Desc: "Każdy agent jest jednostką (i odwrotnie) — łączy predykaty Agent/1 oraz Jednostka/1."
    }
  ];

  function buildTask1(rng, useBase) {
    var sk = useBase ? SKINS_T1[0] : pick(rng, SKINS_T1.slice(1));
    var H = sk.hero, R = sk.ruler;
    var Man = sk.pMan, Pep = sk.pPeople, Sub = sk.pSub, Grp = sk.pGroup, Rul = sk.pRuler, Loy = sk.pLoyal, Hat = sk.pHate, Act = sk.pAct;

    var story = [
      "1. " + sk.s1, "2. " + sk.s2, "3. " + sk.s3, "4. " + sk.s4,
      "5. " + sk.s5, "6. " + sk.s6, "7. " + sk.s7, "8. " + sk.s8
    ];

    // Pytanie 1A: losowo zdanie 5 (XOR) albo zdanie 7 (tylko na tych wladcow...)
    var q1aPool = [
      {
        prompt: "Wskaż poprawną formalizację zdania (7): „" + sk.s7 + "”",
        correct: "∀x ∀y [" + Pep + "(x) ∧ " + Rul + "(y) ∧ " + Act + "(x, y)] ⇒ ¬" + Loy + "(x, y)",
        opts: [
          { t: "∀x ∀y [" + Pep + "(x) ∧ " + Rul + "(y) ∧ " + Act + "(x, y)] ⇒ ¬" + Loy + "(x, y)", ok: true },
          { t: "∀x ∀y [" + Pep + "(x) ∧ " + Rul + "(y) ∧ ¬" + Loy + "(x, y)] ⇒ " + Act + "(x, y)",
            why: "Odwrócony kierunek implikacji! Taki zapis oznaczałby, że każdy, kto nie jest lojalny wobec władcy, ZAWSZE dokonuje zamachu." },
          { t: "∃x ∃y [" + Pep + "(x) ∧ " + Rul + "(y) ∧ " + Act + "(x, y) ∧ ¬" + Loy + "(x, y)]",
            why: "Zły kwantyfikator (∃ zamiast ∀) — to ogólna zasada dla wszystkich, a nie fakt o jednej parze." },
          { t: "∀x ∀y [" + Pep + "(x) ∧ " + Rul + "(y) ∧ " + Act + "(x, y) ∧ ¬" + Loy + "(x, y)]",
            why: "Pułapka ∀ z ∧! Taki zapis twierdziłby, że absolutnie każda para (x, y) we Wszechświecie dokonuje na sobie zamachu." }
        ],
        explain: "Słowo „tylko” wyznacza warunek konieczny: jeśli x (z klasy " + Pep + ") i y (" + Rul + ") spełniają " + Act + "(x, y), to z konieczności ¬" + Loy + "(x, y)."
      },
      {
        prompt: "Wskaż poprawną formalizację zdania (5): „" + sk.s5 + "”",
        correct: "∀x " + Grp + "(x) ⇒ [" + Loy + "(x, " + R + ") ⊻ " + Hat + "(x, " + R + ")]",
        opts: [
          { t: "∀x " + Grp + "(x) ⇒ [" + Loy + "(x, " + R + ") ⊻ " + Hat + "(x, " + R + ")]", ok: true },
          { t: "∀x " + Grp + "(x) ⇒ [" + Loy + "(x, " + R + ") ∧ " + Hat + "(x, " + R + ")]",
            why: "Koniunkcja ∧ oznaczałaby, że każdy jednocześnie był lojalny I nienawidził!" },
          { t: "∀x [" + Grp + "(x) ∧ (" + Loy + "(x, " + R + ") ⊻ " + Hat + "(x, " + R + "))]",
            why: "Kwantyfikator ogólny ∀x z koniunkcją ∧ oznacza, że każdy obiekt we Wszechświecie jest z klasy " + Grp + "!" },
          { t: "∃x " + Grp + "(x) ⇒ [" + Loy + "(x, " + R + ") ∨ " + Hat + "(x, " + R + ")]",
            why: "Po pierwsze ∃ zamiast ∀ („wszyscy”), po drugie zwykłe ∨ nie wyklucza jednoczesnej lojalności i nienawiści (albo… albo… to ⊻)." }
        ],
        explain: "Spójnik „albo…, albo…” zapisujemy jako alternatywę rozłączną ⊻ (XOR), a kwantyfikator ∀x łączymy z implikacją ⇒."
      }
    ];
    var q1a = useBase ? q1aPool[0] : pick(rng, q1aPool);

    var q1b = {
      prompt: "Baza (1)–(8) jest NIEKOMPLETNA formalnie — brakuje jednego oczywistego aksjomatu łączącego dwa różne predykaty. Którego?",
      opts: [
        { t: "∀x [" + Pep + "(x) ⇔ " + Man + "(x)]", ok: true },
        { t: "∀x [" + Grp + "(x) ⇒ " + Sub + "(x)]",
          why: "W bazie (3) mamy już " + Sub + "(x) ⇒ " + Grp + "(x); odwrotna implikacja nie jest prawdziwa ani nie pomaga połączyć (1) z (7)." },
        { t: "∀x [" + Rul + "(x) ⇒ " + Man + "(x)]",
          why: "Wiedza o tym, że " + R + " jest z klasy " + Man + ", nie łączy " + Man + "(" + H + ") z przesłanką " + Pep + "(x) w zdaniu (7)." },
        { t: "∀x ∀y [" + Loy + "(x, y) ⇔ " + Loy + "(y, x)]",
          why: "Lojalność nie musi być symetryczna i nie usuwa luki między predykatami " + Man + " a " + Pep + "." }
      ],
      explain: "Zdanie (1) używa predykatu " + Man + "(" + H + "), a reguła (7) wymaga " + Pep + "(x). Komputer nie wie, że to synonimy, dopóki nie dodamy aksjomatu (9): ∀x [" + Pep + "(x) ⇔ " + Man + "(x)]."
    };

    // Pytanie 2A: losowo CNF dla (5) XOR, (7) implikacja z koniunkcja, albo (6) Skolemizacja
    var q2aPool = [
      {
        prompt: "Przekształć zdanie (5) do postaci CNF:  ∀x " + Grp + "(x) ⇒ [" + Loy + "(x, " + R + ") ⊻ " + Hat + "(x, " + R + ")]",
        opts: [
          { t: "(¬" + Grp + "(x) ∨ " + Loy + "(x, " + R + ") ∨ " + Hat + "(x, " + R + "))  ∧  (¬" + Grp + "(x) ∨ ¬" + Loy + "(x, " + R + ") ∨ ¬" + Hat + "(x, " + R + "))", ok: true },
          { t: "¬" + Grp + "(x) ∨ " + Loy + "(x, " + R + ") ∨ " + Hat + "(x, " + R + ")",
            why: "To jest CNF dla zwykłej alternatywy ∨ — zgubiłeś(-aś) drugą klauzulę wykluczającą jednoczesną prawdziwość obu członów XOR!" },
          { t: "(" + Grp + "(x) ∨ " + Loy + "(x, " + R + ") ∨ " + Hat + "(x, " + R + "))  ∧  (" + Grp + "(x) ∨ ¬" + Loy + "(x, " + R + ") ∨ ¬" + Hat + "(x, " + R + "))",
            why: "Błąd przy eliminacji implikacji P ⇒ A ≡ ¬P ∨ A: poprzednik " + Grp + "(x) musi zostać zanegowany!" },
          { t: "¬" + Grp + "(x) ∨ (" + Loy + "(x, " + R + ") ∧ ¬" + Hat + "(x, " + R + ")) ∨ (¬" + Loy + "(x, " + R + ") ∧ " + Hat + "(x, " + R + "))",
            why: "To jest postać DNF (alternatywa koniunkcji), a nie CNF (koniunkcja alternatyw literałów)!" }
        ],
        explain: "P ⇒ (Q ⊻ R) ≡ ¬P ∨ [(Q ∨ R) ∧ (¬Q ∨ ¬R)] ≡ (¬P ∨ Q ∨ R) ∧ (¬P ∨ ¬Q ∨ ¬R) — z jednego zdania z XOR powstają dwie klauzule 5a i 5b."
      },
      {
        prompt: "Przekształć zdanie (7) do postaci CNF:  ∀x ∀y [" + Pep + "(x) ∧ " + Rul + "(y) ∧ " + Act + "(x, y)] ⇒ ¬" + Loy + "(x, y)",
        opts: [
          { t: "¬" + Pep + "(x) ∨ ¬" + Rul + "(y) ∨ ¬" + Act + "(x, y) ∨ ¬" + Loy + "(x, y)", ok: true },
          { t: "¬" + Pep + "(x) ∧ ¬" + Rul + "(y) ∧ ¬" + Act + "(x, y) ∨ ¬" + Loy + "(x, y)",
            why: "Błąd w prawie De Morgana! ¬(A ∧ B ∧ C) zamienia koniunkcje ∧ na alternatywy ∨." },
          { t: "¬" + Pep + "(x) ∨ ¬" + Rul + "(y) ∨ ¬" + Act + "(x, y) ∨ " + Loy + "(x, y)",
            why: "Następnik implikacji (¬" + Loy + "(x, y)) NIE zmienia znaku przy eliminacji implikacji!" },
          { t: Pep + "(x) ∨ " + Rul + "(y) ∨ " + Act + "(x, y) ∨ ¬" + Loy + "(x, y)",
            why: "Poprzednik implikacji musi zostać zanegowany (P ⇒ Q ≡ ¬P ∨ Q)." }
        ],
        explain: "Eliminacja ⇒ daje ¬(A ∧ B ∧ C) ∨ ¬D, a prawo De Morgana zamienia to na pojedynczą klauzulę z czterema zanegowanymi literałami."
      },
      {
        prompt: "Przekształć zdanie (6) do postaci klauzulowej (ze skolemizacją):  ∀x ∃y " + Loy + "(x, y)",
        opts: [
          { t: Loy + "(x, fy(x))", ok: true },
          { t: Loy + "(x, S)",
            why: "Stała Skolema S oznaczałaby, że istnieje JEDNA osoba S, wobec której lojalni są wszyscy (∃y ∀x)! Skoro ∃y stoi po ∀x, potrzebujemy funkcji fy(x)." },
          { t: "¬" + Loy + "(x, fy(x))",
            why: "Skolemizacja nie wprowadza negacji." },
          { t: Loy + "(fx(y), y)",
            why: "Zmienna x jest związana przez ∀x (zostaje zmienną), a skolemizujemy wyłącznie zmienną egzystencjalną y!" }
        ],
        explain: "Kwantyfikator ∃y znajduje się w zasięgu ∀x, więc y zależy od x → zastępujemy y funkcją Skolema fy(x)."
      }
    ];
    var q2a = useBase ? q2aPool[0] : pick(rng, q2aPool);

    var q2b = {
      prompt: "Aby dowieść tezy T = ¬" + Loy + "(" + H + ", " + R + ") metodą rezolucji nie wprost, jaką klauzulę NT (zaprzeczenie tezy) dopisujemy do bazy?",
      opts: [
        { t: Loy + "(" + H + ", " + R + ")", ok: true },
        { t: "¬" + Loy + "(" + H + ", " + R + ")",
          why: "To jest sama teza T, a nie jej zaprzeczenie NT! W dowodzie nie wprost zakładamy ¬T." },
        { t: "¬" + Act + "(" + H + ", " + R + ")",
          why: "Zaprzeczamy TEZIE (pytaniu o lojalność), a nie faktowi (8) z bazy wiedzy." },
        { t: "∃x " + Loy + "(x, " + R + ")",
          why: "Teza dotyczy konkretnie pary (" + H + ", " + R + "), więc jej negacją jest pojedynczy literał podstawiony " + Loy + "(" + H + ", " + R + ")." }
      ],
      explain: "Teza to T = ¬" + Loy + "(" + H + ", " + R + "), więc NT = ¬T = ¬¬" + Loy + "(" + H + ", " + R + ") ≡ " + Loy + "(" + H + ", " + R + ")."
    };

    var clauses = [
      { id: "C1", text: Man + "(" + H + ")", role: "kb", src: "zd. 1" },
      { id: "C2", text: Sub + "(" + H + ")", role: "kb", src: "zd. 2" },
      { id: "C3", text: "¬" + Sub + "(x) ∨ " + Grp + "(x)", role: "kb", src: "zd. 3" },
      { id: "C4", text: Rul + "(" + R + ")", role: "kb", src: "zd. 4" },
      { id: "C5a", text: "¬" + Grp + "(x) ∨ " + Loy + "(x, " + R + ") ∨ " + Hat + "(x, " + R + ")", role: "kb", src: "zd. 5a" },
      { id: "C5b", text: "¬" + Grp + "(x) ∨ ¬" + Loy + "(x, " + R + ") ∨ ¬" + Hat + "(x, " + R + ")", role: "kb", src: "zd. 5b" },
      { id: "C6", text: Loy + "(x, fy(x))", role: "kb", src: "zd. 6 (Skolem)" },
      { id: "C7", text: "¬" + Pep + "(x) ∨ ¬" + Rul + "(y) ∨ ¬" + Act + "(x, y) ∨ ¬" + Loy + "(x, y)", role: "kb", src: "zd. 7" },
      { id: "C8", text: Act + "(" + H + ", " + R + ")", role: "kb", src: "zd. 8" },
      { id: "C9a", text: "¬" + Pep + "(x) ∨ " + Man + "(x)", role: "kb", src: "aksjomat 9a" },
      { id: "C9b", text: Pep + "(x) ∨ ¬" + Man + "(x)", role: "kb", src: "aksjomat 9b" },
      { id: "NT", text: Loy + "(" + H + ", " + R + ")", role: "nt", src: "negacja tezy" }
    ];

    var refSteps = [
      ["NT", "C7"],
      ["R1", "C8"],
      ["R2", "C4"],
      ["R3", "C9b"],
      ["R4", "C1"]
    ];

    return {
      taskId: 1,
      title: "Zadanie 1: Zamach i lojalność (" + H + " i " + R + ")",
      worldName: sk.worldName,
      story: story,
      question: sk.qText,
      missingHint: sk.s9Desc,
      q1a: { prompt: q1a.prompt, opts: shuffle(rng, q1a.opts), explain: q1a.explain },
      q1b: { prompt: q1b.prompt, opts: shuffle(rng, q1b.opts), explain: q1b.explain },
      q2a: { prompt: q2a.prompt, opts: shuffle(rng, q2a.opts), explain: q2a.explain },
      q2b: { prompt: q2b.prompt, opts: shuffle(rng, q2b.opts), explain: q2b.explain },
      clauses: clauses,
      refSteps: refSteps,
      altRefSteps: null,
      extraQ: null
    };
  }

  // --- RODZINA 2: Co jest pozywieniem? (baza: Zadanie 2 - Jan, Adam, Basia, orzeszki) ---
  var SKINS_T2 = [
    {
      isBase: true,
      worldName: "Jan, Adam, Basia i orzeszki (wersja bazowa z lab4.pdf)",
      gourmand: "Jan", eater1: "Adam", eater2: "Basia",
      food1: "Jabłko", food2: "Kurczak", mystery: "Orzeszki", mysteryPl: "orzeszki",
      pFood: "Pożywienie", pLike: "Lubi", pEat: "Je", pAlive: "Żyje", pKill: "Zabija",
      s1: "Jan lubi każdy rodzaj pożywienia.",
      s2: "Jabłka są pożywieniem.",
      s3: "Kurczak jest pożywieniem.",
      s4: "Cokolwiek, co ktokolwiek je i go nie zabija, jest pożywieniem.",
      s5: "Adam je orzeszki i wciąż żyje.",
      s6: "Basia je wszystko to, co Adam.",
      qText: "Udowodnij metodą rezolucji, że Jan lubi orzeszki (∀x Orzeszki(x) ⇒ Lubi(Jan, x)). Bonus: jakie pożywienie je Basia?"
    },
    {
      worldName: "Kosmiczna stołówka (wariant izomorficzny)",
      gourmand: "Leo", eater1: "Ewa", eater2: "Ola",
      food1: "Baton", food2: "Kryl", mystery: "Algi", mysteryPl: "algi",
      pFood: "Pokarm", pLike: "Lubi", pEat: "Je", pAlive: "Żyje", pKill: "Zabija",
      s1: "Leo lubi każdy rodzaj pokarmu.",
      s2: "Batony są pokarmem.",
      s3: "Kryl jest pokarmem.",
      s4: "Cokolwiek, co ktokolwiek je i go nie zabija, jest pokarmem.",
      s5: "Ewa je algi i wciąż żyje.",
      s6: "Ola je wszystko to, co Ewa.",
      qText: "Udowodnij metodą rezolucji, że Leo lubi algi (∀x Algi(x) ⇒ Lubi(Leo, x))."
    },
    {
      worldName: "Wyprawa polarna (wariant izomorficzny)",
      gourmand: "Piotr", eater1: "Tomek", eater2: "Ania",
      food1: "Ryba", food2: "Chleb", mystery: "Jagody", mysteryPl: "jagody",
      pFood: "Pożywienie", pLike: "Lubi", pEat: "Je", pAlive: "Żyje", pKill: "Truje",
      s1: "Piotr lubi każdy rodzaj pożywienia.",
      s2: "Ryby są pożywieniem.",
      s3: "Chleb jest pożywieniem.",
      s4: "Cokolwiek, co ktokolwiek je i go nie truje, jest pożywieniem.",
      s5: "Tomek je jagody i wciąż żyje.",
      s6: "Ania je wszystko to, co Tomek.",
      qText: "Udowodnij metodą rezolucji, że Piotr lubi jagody (∀x Jagody(x) ⇒ Lubi(Piotr, x))."
    },
    {
      worldName: "Kuchnia studencka (wariant izomorficzny)",
      gourmand: "Marek", eater1: "Kamil", eater2: "Zosia",
      food1: "Tost", food2: "Zupa", mystery: "Grzyby", mysteryPl: "grzyby",
      pFood: "Jadalne", pLike: "Lubi", pEat: "Je", pAlive: "Zdrowy", pKill: "Szkodzi",
      s1: "Marek lubi wszystko, co jest jadalne.",
      s2: "Tosty są jadalne.",
      s3: "Zupa jest jadalna.",
      s4: "Cokolwiek, co ktokolwiek je i mu nie szkodzi, jest jadalne.",
      s5: "Kamil je grzyby i jest zdrowy.",
      s6: "Zosia je wszystko to, co Kamil.",
      qText: "Udowodnij metodą rezolucji, że Marek lubi grzyby (∀x Grzyby(x) ⇒ Lubi(Marek, x))."
    }
  ];

  function buildTask2(rng, useBase) {
    var sk = useBase ? SKINS_T2[0] : pick(rng, SKINS_T2.slice(1));
    var G = sk.gourmand, E1 = sk.eater1, E2 = sk.eater2;
    var F1 = sk.food1, F2 = sk.food2, M = sk.mystery;
    var Food = sk.pFood, Like = sk.pLike, Eat = sk.pEat, Alive = sk.pAlive, Kill = sk.pKill;

    var story = [
      "1. " + sk.s1, "2. " + sk.s2, "3. " + sk.s3,
      "4. " + sk.s4, "5. " + sk.s5, "6. " + sk.s6
    ];

    var q1aPool = [
      {
        prompt: "Wskaż poprawną formalizację zdania (4): „" + sk.s4 + "” (gdzie " + Eat + "(x, y) = x je y, a " + Kill + "(y, x) = y szkodzi/zabija x)",
        opts: [
          { t: "∀x ∀y [" + Eat + "(x, y) ∧ ¬" + Kill + "(y, x)] ⇒ " + Food + "(y)", ok: true },
          { t: "∀x ∀y [" + Eat + "(x, y) ∧ ¬" + Kill + "(x, y)] ⇒ " + Food + "(y)",
            why: "Odwrócona kolejność argumentów w " + Kill + "! To produkt y (nie) zabija jedzącego x, a nie x zabija y!" },
          { t: "∀x ∀y [" + Eat + "(x, y) ∧ ¬" + Kill + "(y, x)] ⇒ " + Food + "(x)",
            why: "Pożywieniem jest zjadany obiekt y, a nie jedząca osoba x!" },
          { t: "∃x ∀y [" + Eat + "(x, y) ∨ ¬" + Kill + "(y, x)] ⇒ " + Food + "(y)",
            why: "Zły spójnik (∨ zamiast ∧) oraz kwantyfikator (ma być „ktokolwiek” i „cokolwiek”, czyli ∀x ∀y)." }
        ],
        explain: "Dla każdego konsumenta x i każdego obiektu y: jeśli x je y ORAZ y nie zabija/nie szkodzi x, to y jest z klasy " + Food + "."
      },
      {
        prompt: "Wskaż poprawną formalizację zdania (5): „" + sk.s5 + "” (traktując „" + sk.mysteryPl + "” jako predykat " + M + "(x))",
        opts: [
          { t: "[∀x " + M + "(x) ⇒ " + Eat + "(" + E1 + ", x)] ∧ " + Alive + "(" + E1 + ")", ok: true },
          { t: "[∀x " + M + "(x) ∧ " + Eat + "(" + E1 + ", x)] ∧ " + Alive + "(" + E1 + ")",
            why: "∀x (" + M + "(x) ∧ …) oznaczałoby, że wszystko we Wszechświecie jest z klasy " + M + "!" },
          { t: "∀x " + Eat + "(" + E1 + ", x) ⇒ " + M + "(x)",
            why: "Odwrócona implikacja (oznaczałaby „" + E1 + " je TYLKO " + sk.mysteryPl + "”) i zgubiony fakt " + Alive + "(" + E1 + ")!" },
          { t: "[∀x " + M + "(x) ⇒ " + Eat + "(x, " + E1 + ")] ∧ " + Alive + "(" + E1 + ")",
            why: "Odwrócone argumenty w " + Eat + ": to " + E1 + " je x, a nie x zjada " + E1 + "!" }
        ],
        explain: "Zdanie rozbija się na koniunkcję dwóch faktów: (5a) ∀x " + M + "(x) ⇒ " + Eat + "(" + E1 + ", x) oraz (5b) " + Alive + "(" + E1 + ")."
      }
    ];
    var q1a = useBase ? q1aPool[0] : pick(rng, q1aPool);

    var q1b = {
      prompt: "W bazie (1)–(6) występuje predykat " + Alive + "(x) w (5) oraz ¬" + Kill + "(y, x) w (4). Jaki brakujący aksjomat (7) musi je połączyć?",
      opts: [
        { t: "∀x ∀y [" + Alive + "(x) ⇔ ¬" + Kill + "(y, x)]", ok: true },
        { t: "∀x ∀y [" + Alive + "(x) ⇔ " + Kill + "(y, x)]",
          why: "Brakuje negacji! Skoro x żyje/jest zdrowy, to y go NIE zabiło/nie zaszkodziło mu." },
        { t: "∀x [" + Food + "(x) ⇔ " + M + "(x)]",
          why: "Nie każde pożywienie jest z klasy " + M + " (są też np. " + F1 + " i " + F2 + ")!" },
        { t: "∀x [" + Like + "(" + G + ", x) ⇒ " + Eat + "(" + E1 + ", x)]",
          why: "To nie wynika z historii i nie rozwiązuje luki między " + Alive + " a ¬" + Kill + "." }
      ],
      explain: "Skoro " + E1 + " wciąż spełnia " + Alive + "(" + E1 + "), to nic (w szczególności zjedzony obiekt y) go nie zabiło: ∀x ∀y [" + Alive + "(x) ⇔ ¬" + Kill + "(y, x)]."
    };

    var q2aPool = [
      {
        prompt: "Przekształć zdanie (4) do postaci CNF:  ∀x ∀y [" + Eat + "(x, y) ∧ ¬" + Kill + "(y, x)] ⇒ " + Food + "(y)",
        opts: [
          { t: "¬" + Eat + "(x, y) ∨ " + Kill + "(y, x) ∨ " + Food + "(y)", ok: true },
          { t: "¬" + Eat + "(x, y) ∨ ¬" + Kill + "(y, x) ∨ " + Food + "(y)",
            why: "Zgubiona podwójna negacja! ¬(A ∧ ¬B) ≡ ¬A ∨ ¬¬B ≡ ¬A ∨ B — więc " + Kill + "(y, x) musi być DODATNIE." },
          { t: "¬" + Eat + "(x, y) ∧ " + Kill + "(y, x) ∨ " + Food + "(y)",
            why: "Prawo De Morgana zamienia spójnik ∧ na ∨ — w klauzuli CNF wolno łączyć literały wyłącznie przez ∨." },
          { t: Eat + "(x, y) ∨ ¬" + Kill + "(y, x) ∨ ¬" + Food + "(y)",
            why: "Zanegowany następnik zamiast poprzednika! Pamiętaj: P ⇒ Q ≡ ¬P ∨ Q." }
        ],
        explain: "¬[" + Eat + "(x, y) ∧ ¬" + Kill + "(y, x)] ∨ " + Food + "(y) ≡ ¬" + Eat + "(x, y) ∨ ¬¬" + Kill + "(y, x) ∨ " + Food + "(y) ≡ ¬" + Eat + "(x, y) ∨ " + Kill + "(y, x) ∨ " + Food + "(y)."
      },
      {
        prompt: "Przekształć aksjomat (7) do postaci CNF:  ∀x ∀y [" + Alive + "(x) ⇔ ¬" + Kill + "(y, x)]",
        opts: [
          { t: "(¬" + Kill + "(y, x) ∨ ¬" + Alive + "(x))  ∧  (" + Kill + "(y, x) ∨ " + Alive + "(x))", ok: true },
          { t: "¬" + Alive + "(x) ∨ ¬" + Kill + "(y, x)",
            why: "To tylko jedna strona równoważności (" + Alive + " ⇒ ¬" + Kill + "). Równoważność ⇔ rozbija się na DWIE klauzule!" },
          { t: "(¬" + Alive + "(x) ∨ " + Kill + "(y, x))  ∧  (" + Alive + "(x) ∨ ¬" + Kill + "(y, x))",
            why: "Zły znak przy " + Kill + "! Dla A ⇔ ¬B mamy (¬A ∨ ¬B) ∧ (A ∨ B)." },
          { t: "¬" + Kill + "(y, x) ∧ ¬" + Alive + "(x)",
            why: "Błąd: to twierdziłoby, że nikt nie żyje i nic nie zabija!" }
        ],
        explain: "A ⇔ ¬B ≡ (A ⇒ ¬B) ∧ (¬B ⇒ A) ≡ (¬A ∨ ¬B) ∧ (B ∨ A). Daje to klauzule 7a i 7b."
      }
    ];
    var q2a = useBase ? q2aPool[0] : pick(rng, q2aPool);

    var q2b = {
      prompt: "Teza to T = ∀x [" + M + "(x) ⇒ " + Like + "(" + G + ", x)]. Jakie klauzule NT otrzymujemy po zaprzeczeniu tezy i skolemizacji (stała S)?",
      opts: [
        { t: "NTa: " + M + "(S)   oraz   NTb: ¬" + Like + "(" + G + ", S)", ok: true },
        { t: "NT: ¬" + M + "(x) ∨ " + Like + "(" + G + ", x)",
          why: "To jest postać CNF samej tezy T, a NIE jej zaprzeczenia NT!" },
        { t: "NT: " + M + "(S) ∨ ¬" + Like + "(" + G + ", S)",
          why: "Uwaga na prawo De Morgana: ¬(¬A ∨ B) daje KONIUNKCJĘ (A ∧ ¬B), czyli DWIE osobne klauzule, a nie alternatywę ∨!" },
        { t: "NTa: ¬" + M + "(S)   oraz   NTb: " + Like + "(" + G + ", S)",
          why: "Odwrócone znaki! Zaprzeczenie „każdy M jest lubiany” to „istnieje M, który NIE jest lubiany”." }
      ],
      explain: "¬[∀x (¬" + M + "(x) ∨ " + Like + "(" + G + ", x))] ≡ ∃x [" + M + "(x) ∧ ¬" + Like + "(" + G + ", x)] → po skolemizacji (stała S) rozbijamy koniunkcję na dwie klauzule: " + M + "(S) oraz ¬" + Like + "(" + G + ", S)."
    };

    var clauses = [
      { id: "C1", text: "¬" + Food + "(x) ∨ " + Like + "(" + G + ", x)", role: "kb", src: "zd. 1" },
      { id: "C2", text: "¬" + F1 + "(x) ∨ " + Food + "(x)", role: "kb", src: "zd. 2" },
      { id: "C3", text: "¬" + F2 + "(x) ∨ " + Food + "(x)", role: "kb", src: "zd. 3" },
      { id: "C4", text: "¬" + Eat + "(x, y) ∨ " + Kill + "(y, x) ∨ " + Food + "(y)", role: "kb", src: "zd. 4" },
      { id: "C5a", text: "¬" + M + "(x) ∨ " + Eat + "(" + E1 + ", x)", role: "kb", src: "zd. 5a" },
      { id: "C5b", text: Alive + "(" + E1 + ")", role: "kb", src: "zd. 5b" },
      { id: "C6", text: "¬" + Eat + "(" + E1 + ", x) ∨ " + Eat + "(" + E2 + ", x)", role: "kb", src: "zd. 6" },
      { id: "C7a", text: "¬" + Kill + "(y, x) ∨ ¬" + Alive + "(x)", role: "kb", src: "aksjomat 7a" },
      { id: "C7b", text: Kill + "(y, x) ∨ " + Alive + "(x)", role: "kb", src: "aksjomat 7b" },
      { id: "NTa", text: M + "(S)", role: "nt", src: "negacja tezy (a)" },
      { id: "NTb", text: "¬" + Like + "(" + G + ", S)", role: "nt", src: "negacja tezy (b)" }
    ];

    var refSteps = [
      ["NTa", "C5a"],
      ["NTb", "C1"],
      ["R1", "C4"],
      ["R2", "R3"],
      ["R4", "C7a"],
      ["R5", "C5b"]
    ];

    return {
      taskId: 2,
      title: "Zadanie 2: Co jest pożywieniem? (" + G + ", " + E1 + ", " + E2 + " i " + sk.mysteryPl + ")",
      worldName: sk.worldName,
      story: story,
      question: sk.qText,
      missingHint: "Łączy stan " + Alive + "(x) z brakiem szkody/śmierci ¬" + Kill + "(y, x).",
      q1a: { prompt: q1a.prompt, opts: shuffle(rng, q1a.opts), explain: q1a.explain },
      q1b: { prompt: q1b.prompt, opts: shuffle(rng, q1b.opts), explain: q1b.explain },
      q2a: { prompt: q2a.prompt, opts: shuffle(rng, q2a.opts), explain: q2a.explain },
      q2b: { prompt: q2b.prompt, opts: shuffle(rng, q2b.opts), explain: q2b.explain },
      clauses: clauses,
      refSteps: refSteps,
      altRefSteps: null,
      extraQ: {
        prompt: "Podpunkt (d): Zrezolwuj w silniku (lub przeanalizuj) klauzule C5a i C6 — jakie pożywienie z bazy wiedzy z pewnością je " + E2 + "?",
        choices: shuffle(rng, [sk.mysteryPl, F1.toLowerCase(), F2.toLowerCase()]),
        answer: sk.mysteryPl,
        explain: "Rezolucja C5a (¬" + M + "(x) ∨ " + Eat + "(" + E1 + ", x)) z C6 (¬" + Eat + "(" + E1 + ", x) ∨ " + Eat + "(" + E2 + ", x)) daje ¬" + M + "(x) ∨ " + Eat + "(" + E2 + ", x), czyli " + E2 + " je " + sk.mysteryPl + "!"
      }
    };
  }

  // --- RODZINA 3: Czy bohater zyje? (baza: Zadanie 3 - Markus, Wezuwiusz 79, 2026) ---
  var SKINS_T3 = [
    {
      isBase: true,
      worldName: "Markus i wybuch Wezuwiusza (wersja bazowa z lab4.pdf)",
      hero: "Markus", city: "Pompeje", citizen: "Pompejańczyk", disaster: "wybuchu Wezuwiusza",
      birth: 40, disYear: 79, maxAge: 150, nowYear: 2026
    },
    {
      worldName: "Lukrecjusz w Herkulanum (wariant izomorficzny)",
      hero: "Lukrecjusz", city: "Herkulanum", citizen: "Herkulańczyk", disaster: "wybuchu Wezuwiusza",
      birth: 34, disYear: 79, maxAge: 140, nowYear: 2026
    },
    {
      worldName: "Oktawian w Stabiach (wariant izomorficzny)",
      hero: "Oktawian", city: "Stabie", citizen: "Stabianin", disaster: "erupcji Wezuwiusza",
      birth: 45, disYear: 79, maxAge: 130, nowYear: 2025
    },
    {
      worldName: "Helena z Helike (wariant izomorficzny)",
      hero: "Helena", city: "Helike", citizen: "Helikijczyk", disaster: "trzęsienia ziemi i tsunami",
      birth: 28, disYear: 62, maxAge: 120, nowYear: 2026
    },
    {
      worldName: "Kassandra z Antiochii (wariant izomorficzny)",
      hero: "Kassandra", city: "Antiochia", citizen: "Antiocheńczyk", disaster: "wielkiego trzęsienia ziemi",
      birth: 52, disYear: 115, maxAge: 150, nowYear: 2026
    }
  ];

  function buildTask3(rng, useBase) {
    var sk = useBase ? SKINS_T3[0] : pick(rng, SKINS_T3.slice(1));
    var H = sk.hero, Cit = sk.citizen;
    var B = sk.birth, D = sk.disYear, L = sk.maxAge, N = sk.nowYear;

    var story = [
      "1. " + H + " urodził(a) się w roku " + B + " n.e. (i był(a) człowiekiem oraz obywatelem miasta " + sk.city + ").",
      "2. Miasto " + sk.city + " zostało zniszczone w wyniku " + sk.disaster + " w roku " + D + " n.e. — katastrofa zabiła wszystkich mieszkańców (" + Cit + ").",
      "3. Do tej pory żaden z ludzi nie żył dłużej niż " + L + " lat.",
      "4. Obecnie mamy rok " + N + " (Teraz = " + N + ")."
    ];

    var q1aPool = [
      {
        prompt: "Wskaż poprawną formalizację zdania (3): „Żaden z ludzi nie żył dłużej niż " + L + " lat” (z użyciem predykatu >(t2 − t1, " + L + "))",
        opts: [
          { t: "∀x ∀t1 ∀t2 [Człowiek(x) ∧ Urodzony(x, t1) ∧ >(t2 − t1, " + L + ")] ⇒ ¬Żyje(x, t2)", ok: true },
          { t: "∀x ∀t1 ∀t2 [Człowiek(x) ∧ Urodzony(x, t1) ∧ >(t2 − t1, " + L + ")] ⇒ Żyje(x, t2)",
            why: "Brak negacji przy Żyje(x, t2)! Taki zapis twierdziłby, że każdy starszy niż " + L + " lat nadal żyje!" },
          { t: "∃x ∀t1 ∀t2 [Człowiek(x) ∧ Urodzony(x, t1) ∧ >(t1 − t2, " + L + ")] ⇒ ¬Żyje(x, t2)",
            why: "Dwa błędy: ∃x zamiast ∀x („żaden z ludzi” dotyczy każdego x) oraz odwrócone odejmowanie t1 − t2 zamiast t2 − t1." },
          { t: "∀x ∀t1 ∀t2 [Człowiek(x) ∧ Urodzony(x, t1) ∧ >(t2 − t1, " + L + ") ∧ ¬Żyje(x, t2)]",
            why: "Klasyczna pułapka ∀ z ∧ — tu potrzebujemy implikacji ⇒!" }
        ],
        explain: "Dla każdego człowieka x, roku urodzenia t1 i dowolnego roku t2: jeśli różnica t2 − t1 przekracza " + L + ", to x nie żyje w roku t2."
      },
      {
        prompt: "Wskaż poprawną formalizację faktu z (2): „Katastrofa w roku " + D + " zabiła wszystkich mieszkańców (" + Cit + ")”",
        opts: [
          { t: "∀x [" + Cit + "(x) ⇒ Zmarł(x, " + D + ")]", ok: true },
          { t: "∀x [" + Cit + "(x) ∧ Zmarł(x, " + D + ")]",
            why: "∀x z ∧ oznaczałoby, że każda osoba na świecie była mieszkańcem " + sk.city + " i zmarła w roku " + D + "!" },
          { t: "∃x [" + Cit + "(x) ∧ Zmarł(x, " + D + ")]",
            why: "To mówi tylko o „jakimś” jednym mieszkańcu, a zginęli WSZYSCY mieszkańcy." },
          { t: "∀x [Zmarł(x, " + D + ") ⇒ " + Cit + "(x)]",
            why: "Odwrócony kierunek implikacji — nie pozwoliłby wywnioskować Zmarł(" + H + ", " + D + ") z " + Cit + "(" + H + ")!" }
        ],
        explain: "„Wszyscy mieszkańcy zginęli w roku " + D + "” zapisujemy jako implikację z kwantyfikatorem ogólnym: ∀x [" + Cit + "(x) ⇒ Zmarł(x, " + D + ")]."
      }
    ];
    var q1a = useBase ? q1aPool[0] : pick(rng, q1aPool);

    var q1b = {
      prompt: "Aby móc przeprowadzić dowód ścieżką katastrofy (z predykatem Zmarł(x, t1)), jakiej ogólnej reguły o śmiertelności brakuje w treści zadania?",
      opts: [
        { t: "∀x ∀t1 ∀t2 [Zmarł(x, t1) ∧ >=(t2, t1)] ⇒ ¬Żyje(x, t2)", ok: true },
        { t: "∀x ∀t1 ∀t2 [Zmarł(x, t1) ∧ >=(t1, t2)] ⇒ ¬Żyje(x, t2)",
          why: "Zły kierunek nierówności (>=(t1, t2) znaczy t2 ≤ t1, czyli że x nie żył PRZED swoją śmiercią!)." },
        { t: "∀x ∀t1 [Urodzony(x, t1) ⇒ Żyje(x, " + N + ")]",
          why: "To twierdziłoby, że każdy, kto kiedykolwiek się urodził, żyje do roku " + N + "!" },
        { t: "∀x [Człowiek(x) ⇔ " + Cit + "(x)]",
          why: "Nie każdy człowiek był mieszkańcem " + sk.city + ", a ponadto nie łączy to Zmarł z ¬Żyje." }
      ],
      explain: "Komputer nie wie z góry, że śmierć jest nieodwracalna! Musimy dodać aksjomat: jeśli x zmarł w roku t1 i t2 ≥ t1, to x nie żyje w roku t2."
    };

    var q2aPool = [
      {
        prompt: "Przekształć regułę limitu wieku do postaci CNF:  ∀x ∀t1 ∀t2 [Człowiek(x) ∧ Urodzony(x, t1) ∧ >(t2 − t1, " + L + ")] ⇒ ¬Żyje(x, t2)",
        opts: [
          { t: "¬Człowiek(x) ∨ ¬Urodzony(x, t1) ∨ ¬>(t2 − t1, " + L + ") ∨ ¬Żyje(x, t2)", ok: true },
          { t: "¬Człowiek(x) ∧ ¬Urodzony(x, t1) ∧ ¬>(t2 − t1, " + L + ") ∨ ¬Żyje(x, t2)",
            why: "W prawie De Morgana ¬(A ∧ B ∧ C) wszystkie spójniki ∧ zamieniają się w ∨!" },
          { t: "¬Człowiek(x) ∨ ¬Urodzony(x, t1) ∨ ¬>(t2 − t1, " + L + ") ∨ Żyje(x, t2)",
            why: "Następnik ¬Żyje(x, t2) zachowuje swój znak negacji przy zamianie ⇒ na ∨." },
          { t: "Człowiek(x) ∨ Urodzony(x, t1) ∨ >(t2 − t1, " + L + ") ∨ ¬Żyje(x, t2)",
            why: "Poprzednik implikacji musi zostać zanegowany!" }
        ],
        explain: "P ⇒ Q ≡ ¬P ∨ Q oraz prawo De Morgana ¬(A ∧ B ∧ C) ≡ ¬A ∨ ¬B ∨ ¬C dają klauzulę z czterema zanegowanymi literałami."
      },
      {
        prompt: "Przekształć aksjomat śmiertelności do postaci CNF:  ∀x ∀t1 ∀t2 [Zmarł(x, t1) ∧ >=(t2, t1)] ⇒ ¬Żyje(x, t2)",
        opts: [
          { t: "¬Zmarł(x, t1) ∨ ¬>=(t2, t1) ∨ ¬Żyje(x, t2)", ok: true },
          { t: "¬Zmarł(x, t1) ∨ >=(t2, t1) ∨ ¬Żyje(x, t2)",
            why: "Zanegować trzeba CAŁY poprzednik — także predykat >=(t2, t1)!" },
          { t: "¬Zmarł(x, t1) ∧ ¬>=(t2, t1) ∨ ¬Żyje(x, t2)",
            why: "Koniunkcja w poprzedniku po negacji (De Morgan) zamienia się w alternatywę ∨." },
          { t: "Zmarł(x, t1) ∨ >=(t2, t1) ∨ Żyje(x, t2)",
            why: "Wszystkie znaki są odwrócone." }
        ],
        explain: "Eliminacja implikacji i prawo De Morgana dają: ¬Zmarł(x, t1) ∨ ¬>=(t2, t1) ∨ ¬Żyje(x, t2)."
      }
    ];
    var q2a = useBase ? q2aPool[0] : pick(rng, q2aPool);

    var q2b = {
      prompt: "Chcemy udowodnić tezę T = ¬Żyje(" + H + ", " + N + ") (że " + H + " NIE żyje w roku " + N + "). Jaką klauzulę NT dodajemy do bazy?",
      opts: [
        { t: "Żyje(" + H + ", " + N + ")", ok: true },
        { t: "¬Żyje(" + H + ", " + N + ")",
          why: "To jest sama teza T, a nie jej zaprzeczenie NT!" },
        { t: "¬Zmarł(" + H + ", " + D + ")",
          why: "Teza pyta o to, czy " + H + " żyje w roku " + N + ", a nie o sam rok " + D + "." },
        { t: "Żyje(" + H + ", " + B + ")",
          why: "Pytanie dotyczy bieżącego roku " + N + ", a nie roku urodzenia " + B + "." }
      ],
      explain: "NT = ¬T = ¬(¬Żyje(" + H + ", " + N + ")) ≡ Żyje(" + H + ", " + N + ")."
    };

    var clauses = [
      { id: "C1", text: "Urodzony(" + H + ", " + B + ")", role: "kb", src: "zd. 1a" },
      { id: "C2", text: "Człowiek(" + H + ")", role: "kb", src: "zd. 1b" },
      { id: "C3", text: Cit + "(" + H + ")", role: "kb", src: "zd. 1c" },
      { id: "C4", text: "¬" + Cit + "(x) ∨ Zmarł(x, " + D + ")", role: "kb", src: "zd. 2 (katastrofa)" },
      { id: "C5", text: "¬Człowiek(x) ∨ ¬Urodzony(x, t1) ∨ ¬>(t2 − t1, " + L + ") ∨ ¬Żyje(x, t2)", role: "kb", src: "zd. 3 (limit wieku)" },
      { id: "C6", text: "¬Zmarł(x, t1) ∨ ¬>=(t2, t1) ∨ ¬Żyje(x, t2)", role: "kb", src: "aksjomat śmierci" },
      { id: "C7", text: ">=(" + N + ", " + D + ")", role: "kb", src: "arytmetyka (" + N + " ≥ " + D + ")" },
      { id: "C8", text: ">(" + N + " − " + B + ", " + L + ")", role: "kb", src: "arytmetyka (" + (N - B) + " > " + L + ")" },
      { id: "NT", text: "Żyje(" + H + ", " + N + ")", role: "nt", src: "negacja tezy" }
    ];

    // Sciezka 1 (Katastrofa): NT + C6 -> + C7 -> + C4 -> + C3 -> □
    var refStepsPath1 = [
      ["NT", "C6"],
      ["R1", "C7"],
      ["R2", "C4"],
      ["R3", "C3"]
    ];
    // Sciezka 2 (Limit wieku): NT + C5 -> + C2 -> + C1 -> + C8 -> □
    var refStepsPath2 = [
      ["NT", "C5"],
      ["R1", "C2"],
      ["R2", "C1"],
      ["R3", "C8"]
    ];

    return {
      taskId: 3,
      title: "Zadanie 3: Czy " + H + " żyje w roku " + N + "?",
      worldName: sk.worldName,
      story: story,
      question: "Czy " + H + " żyje w roku " + N + "? Udowodnij ¬Żyje(" + H + ", " + N + ") metodą rezolucji (dowolną z poprawnych ścieżek!) i określ, na ile niezależnych sposobów można to wykazać.",
      missingHint: "Reguła śmiertelności: kto zmarł w roku t1, ten nie żyje w żadnym roku t2 ≥ t1.",
      q1a: { prompt: q1a.prompt, opts: shuffle(rng, q1a.opts), explain: q1a.explain },
      q1b: { prompt: q1b.prompt, opts: shuffle(rng, q1b.opts), explain: q1b.explain },
      q2a: { prompt: q2a.prompt, opts: shuffle(rng, q2a.opts), explain: q2a.explain },
      q2b: { prompt: q2b.prompt, opts: shuffle(rng, q2b.opts), explain: q2b.explain },
      clauses: clauses,
      refSteps: refStepsPath1,
      altRefSteps: refStepsPath2,
      extraQ: {
        prompt: "Na ile niezależnych sposobów można formalnie wykazać, że " + H + " nie żyje w roku " + N + "?",
        choices: ["1", "2", "3"],
        answer: "2",
        explain: "Na 2 niezależne sposoby: (1) przez katastrofę w roku " + D + " i regułę śmiertelności, ORAZ (2) przez limit wieku (" + N + " − " + B + " = " + (N - B) + " > " + L + " lat)."
      }
    };
  }

  function generateProblem(seed, mode, forcedTask, useBase) {
    var rng = mulberry32(seed * 7919 + 104729);
    var taskChoice = forcedTask || (1 + (Math.abs(seed) % 3));
    if (mode === "exam") {
      // W trybie egzaminacyjnym ziarno losuje zarowno typ zadania (1..3), jak i izomorficzny swiat!
      taskChoice = 1 + Math.floor(rng() * 3);
      useBase = false;
    }
    if (taskChoice === 1) return buildTask1(rng, useBase);
    if (taskChoice === 2) return buildTask2(rng, useBase);
    return buildTask3(rng, useBase);
  }
"""


_RES_CATALOG_HTML = r"""
  <div class="res-cat-wrap">
    <button type="button" class="res-cat-btn">📚 Rozwiń pełne opracowanie bazowe lab4.pdf (Zadania 1, 2 i 3 — wszystkie formuły, CNF, rezolucje i przypis o „only”)</button>
    <div class="res-cat-body" style="display:none">
      <h5 style="margin:4px 0 6px 0;color:#1864ab">Zadanie 1 — Markus, Cezar i Pompeje</h5>
      <p style="margin:0 0 6px 0;font-size:12.5px"><b>Stałe:</b> <code>Markus, Cezar</code> • <b>Predykaty:</b> <code>Człowiek/1, Pompejańczyk/1, Rzymianin/1, Władca/1, Lojalny/2, Nienawidzi/2, Pdz/2, Ludzie/1</code></p>
      <table class="res-ctbl">
        <thead><tr><th>Nr</th><th>Zdanie / Aksjomat</th><th>Formuła FOPL</th><th>Postać CNF</th></tr></thead>
        <tbody>
          <tr><td>1</td><td>Markus był człowiekiem.</td><td><code>Człowiek(Markus)</code></td><td><code>Człowiek(Markus)</code></td></tr>
          <tr><td>2</td><td>Markus był pompejańczykiem.</td><td><code>Pompejańczyk(Markus)</code></td><td><code>Pompejańczyk(Markus)</code></td></tr>
          <tr><td>3</td><td>Wszyscy pompejańczycy byli Rzymianami.</td><td><code>∀x Pompejańczyk(x) ⇒ Rzymianin(x)</code></td><td><code>¬Pompejańczyk(x) ∨ Rzymianin(x)</code></td></tr>
          <tr><td>4</td><td>Cezar był władcą.</td><td><code>Władca(Cezar)</code></td><td><code>Władca(Cezar)</code></td></tr>
          <tr><td>5</td><td>Wszyscy Rzymianie albo byli lojalni wobec Cezara, albo go nienawidzili.</td><td><code>∀x Rzymianin(x) ⇒ [Lojalny(x, Cezar) ⊻ Nienawidzi(x, Cezar)]</code></td><td><code>5a: ¬Rzymianin(x) ∨ Lojalny(x, Cezar) ∨ Nienawidzi(x, Cezar)</code><br><code>5b: ¬Rzymianin(x) ∨ ¬Lojalny(x, Cezar) ∨ ¬Nienawidzi(x, Cezar)</code></td></tr>
          <tr><td>6</td><td>Każdy jest lojalny wobec kogoś.</td><td><code>∀x ∃y Lojalny(x, y)</code></td><td><code>Lojalny(x, fy(x))</code> <i>(funkcja Skolema)</i></td></tr>
          <tr><td>7</td><td>Ludzie próbują dokonać zamachu tylko na tych władców, wobec których nie są lojalni.</td><td><code>∀x ∀y [Ludzie(x) ∧ Władca(y) ∧ Pdz(x, y)] ⇒ ¬Lojalny(x, y)</code></td><td><code>¬Ludzie(x) ∨ ¬Władca(y) ∨ ¬Pdz(x, y) ∨ ¬Lojalny(x, y)</code></td></tr>
          <tr><td>8</td><td>Markus próbował dokonać zamachu na Cezara.</td><td><code>Pdz(Markus, Cezar)</code></td><td><code>Pdz(Markus, Cezar)</code></td></tr>
          <tr><td><b>9 (uzup.)</b></td><td><i>Brakujący aksjomat łączący Ludzie/1 z Człowiek/1</i></td><td><code>∀x [Ludzie(x) ⇔ Człowiek(x)]</code></td><td><code>9a: ¬Ludzie(x) ∨ Człowiek(x)</code><br><code>9b: Ludzie(x) ∨ ¬Człowiek(x)</code></td></tr>
          <tr><td><b>NT</b></td><td><i>Negacja tezy T = ¬Lojalny(Markus, Cezar)</i></td><td><code>¬(¬Lojalny(Markus, Cezar))</code></td><td><code>Lojalny(Markus, Cezar)</code></td></tr>
        </tbody>
      </table>
      <div style="font-size:12px;background:#fff9db;border-left:3px solid #f08c00;padding:5px 8px;margin:6px 0">
        <b>Przypis z lab4.pdf o angielskim zdaniu 7:</b> <i>„People only try to assassinate rulers they are not loyal to”</i> ma dwie interpretacje:
        (1) <b>użyta w tłumaczeniu:</b> <i>próbują dokonać zamachu TYLKO na nielojalnych władców</i> (nie próbują na lojalnych → <code>Pdz ⇒ ¬Lojalny</code>);
        (2) dosłowne angielskie „only try” = <i>tylko PRÓBUJĄ (nigdy im się nie udaje!)</i> — słynna wieloznaczność zasięgu przysłówka <i>only</i>!
      </div>
      <p style="margin:4px 0 10px 0;font-size:12.5px"><b>Dowód rezolucyjny (Zad. 1):</b> <code>NT + C7 {x↦Markus, y↦Cezar} → ¬Ludzie(M) ∨ ¬Władca(C) ∨ ¬Pdz(M,C)</code> → <code>+ C8 → ¬Ludzie(M) ∨ ¬Władca(C)</code> → <code>+ C4 → ¬Ludzie(M)</code> → <code>+ C9b {x↦Markus} → ¬Człowiek(M)</code> → <code>+ C1 → □</code>.</p>

      <h5 style="margin:8px 0 6px 0;color:#1864ab">Zadanie 2 — Jan, Adam, Basia i orzeszki</h5>
      <table class="res-ctbl">
        <thead><tr><th>Nr</th><th>Zdanie / Aksjomat</th><th>Formuła FOPL</th><th>Postać CNF</th></tr></thead>
        <tbody>
          <tr><td>1</td><td>Jan lubi każdy rodzaj pożywienia.</td><td><code>∀x Pożywienie(x) ⇒ Lubi(Jan, x)</code></td><td><code>¬Pożywienie(x) ∨ Lubi(Jan, x)</code></td></tr>
          <tr><td>2</td><td>Jabłka są pożywieniem.</td><td><code>∀x Jabłko(x) ⇒ Pożywienie(x)</code></td><td><code>¬Jabłko(x) ∨ Pożywienie(x)</code></td></tr>
          <tr><td>3</td><td>Kurczak jest pożywieniem.</td><td><code>∀x Kurczak(x) ⇒ Pożywienie(x)</code></td><td><code>¬Kurczak(x) ∨ Pożywienie(x)</code></td></tr>
          <tr><td>4</td><td>Cokolwiek, co ktokolwiek je i go nie zabija, jest pożywieniem.</td><td><code>∀x ∀y [Je(x, y) ∧ ¬Zabija(y, x)] ⇒ Pożywienie(y)</code></td><td><code>¬Je(x, y) ∨ Zabija(y, x) ∨ Pożywienie(y)</code></td></tr>
          <tr><td>5</td><td>Adam je orzeszki i wciąż żyje.</td><td><code>[∀x Orzeszki(x) ⇒ Je(Adam, x)] ∧ Żyje(Adam)</code></td><td><code>5a: ¬Orzeszki(x) ∨ Je(Adam, x)</code><br><code>5b: Żyje(Adam)</code></td></tr>
          <tr><td>6</td><td>Basia je wszystko to, co Adam.</td><td><code>∀x Je(Adam, x) ⇒ Je(Basia, x)</code></td><td><code>¬Je(Adam, x) ∨ Je(Basia, x)</code></td></tr>
          <tr><td><b>7 (uzup.)</b></td><td><i>Brakujący aksjomat łączący Żyje/1 z ¬Zabija/2</i></td><td><code>∀x ∀y [Żyje(x) ⇔ ¬Zabija(y, x)]</code></td><td><code>7a: ¬Zabija(y, x) ∨ ¬Żyje(x)</code><br><code>7b: Zabija(y, x) ∨ Żyje(x)</code></td></tr>
          <tr><td><b>NT</b></td><td><i>Negacja tezy T = ∀x Orzeszki(x) ⇒ Lubi(Jan, x)</i></td><td><code>∃x [Orzeszki(x) ∧ ¬Lubi(Jan, x)]</code></td><td><code>NTa: Orzeszki(S)</code>, <code>NTb: ¬Lubi(Jan, S)</code> <i>(stała Skolema S)</i></td></tr>
        </tbody>
      </table>
      <p style="margin:4px 0 10px 0;font-size:12.5px"><b>Dowód (c):</b> <code>NTa + C5a {x↦S} → Je(Adam, S)</code>; <code>NTb + C1 {x↦S} → ¬Pożywienie(S)</code>; <code>Je(Adam, S) + C4 {x↦Adam, y↦S} → Zabija(S, Adam) ∨ Pożywienie(S)</code>; <code>+ ¬Pożywienie(S) → Zabija(S, Adam)</code>; <code>+ C7a {y↦S, x↦Adam} → ¬Żyje(Adam)</code>; <code>+ C5b → □</code>.<br>
      <b>Odpowiedź (d) — Co je Basia?</b> Rezolucja <code>C5a</code> z <code>C6</code> daje <code>¬Orzeszki(x) ∨ Je(Basia, x)</code>, tj. <code>∀x Orzeszki(x) ⇒ Je(Basia, x)</code> — <b>Basia je orzeszki</b>!</p>

      <h5 style="margin:8px 0 6px 0;color:#1864ab">Zadanie 3 — Czy Markus żyje w roku 2026? (2 niezależne dowody)</h5>
      <table class="res-ctbl">
        <thead><tr><th>Nr</th><th>Znaczenie</th><th>Postać CNF</th></tr></thead>
        <tbody>
          <tr><td>C1–C3</td><td>Fakty o Markusie</td><td><code>Urodzony(Markus, 40)</code>, <code>Człowiek(Markus)</code>, <code>Pompejańczyk(Markus)</code></td></tr>
          <tr><td>C4</td><td>Erupcja Wezuwiusza (79 n.e.) zabiła mieszkańców Pompejów</td><td><code>¬Pompejańczyk(x) ∨ Zmarł(x, 79)</code></td></tr>
          <tr><td>C5</td><td>Żaden człowiek nie żył dłużej niż 150 lat</td><td><code>¬Człowiek(x) ∨ ¬Urodzony(x, t1) ∨ ¬>(t2 − t1, 150) ∨ ¬Żyje(x, t2)</code></td></tr>
          <tr><td><b>C6 (uzup.)</b></td><td>Kto zmarł w roku t1, nie żyje w żadnym roku t2 ≥ t1</td><td><code>¬Zmarł(x, t1) ∨ ¬>=(t2, t1) ∨ ¬Żyje(x, t2)</code></td></tr>
          <tr><td>C7, C8</td><td>Fakty arytmetyczne (Teraz = 2026)</td><td><code>>=(2026, 79)</code> oraz <code>>(2026 − 40, 150)</code></td></tr>
          <tr><td><b>NT</b></td><td>Zaprzeczenie tezy T = ¬Żyje(Markus, 2026)</td><td><code>Żyje(Markus, 2026)</code></td></tr>
        </tbody>
      </table>
      <p style="margin:4px 0 0 0;font-size:12.5px"><b>Sposób 1 (Wezuwiusz):</b> <code>NT + C6 {x↦M, t2↦2026} → ¬Zmarł(M, t1) ∨ ¬>=(2026, t1)</code> → <code>+ C7 {t1↦79} → ¬Zmarł(M, 79)</code> → <code>+ C4 {x↦M} → ¬Pompejańczyk(M)</code> → <code>+ C3 → □</code>.<br>
      <b>Sposób 2 (Limit 150 lat):</b> <code>NT + C5 {x↦M, t2↦2026} → ¬Człowiek(M) ∨ ¬Urodzony(M, t1) ∨ ¬>(2026 − t1, 150)</code> → <code>+ C2 → ¬Urodzony(M, t1) ∨ ¬>(2026 − t1, 150)</code> → <code>+ C1 {t1↦40} → ¬>(2026 − 40, 150)</code> → <code>+ C8 → □</code>.</p>
    </div>
  </div>
"""


_RES_UI_JS = r"""
  var root = document.getElementById("__ROOT__");
  if (!root) return;
  var CFG = __CFG__;
  function $(q) { return root.querySelector(q); }

  var S = {
    mode: CFG.mode,
    seed: CFG.seed,
    taskSel: 1,
    variant: "base",
    prob: null,
    ans: { q1a: null, q1b: null, q2a: null, q2b: null, extra: null },
    // Stan silnika rezolucji w Kroku 3:
    pool: [],      // { id, lits, text, role, src, p1, p2, mguText, lit1, lit2 }
    selected: [],  // [id] (maks 1 wybrana klauzula czekajaca na pare)
    logMsg: "",
    logType: "info",
    hintPair: null,
    emptyId: null, // id klauzuli pustej jesli wyprowadzona
    checked: false,
    reveal: false,
    revealAltPath: false,
    results: null  // [r1, r2, r3]
  };

  function exam() { return S.mode === "exam"; }
  function locked() { return exam() && S.checked; }
  function randomSeed() { return Math.floor(Math.random() * 90000) + 1000; }

  function initPool(prob) {
    S.pool = prob.clauses.map(function(c){
      return {
        id: c.id, lits: parseClause(c.text), text: c.text,
        role: c.role, src: c.src, p1: null, p2: null, mguText: "", lit1: "", lit2: ""
      };
    });
    S.selected = [];
    S.logMsg = "Kliknij DWA dowolne kafelki klauzul poniżej, aby spróbować wykonać krok rezolucji.";
    S.logType = "info";
    S.hintPair = null;
    S.emptyId = null;
  }

  function findClauseById(id) {
    for (var i = 0; i < S.pool.length; i++) if (S.pool[i].id === id) return S.pool[i];
    return null;
  }

  function nextResId() {
    var n = 1;
    S.pool.forEach(function(c){ if (c.role === "res") n++; });
    return "R" + n;
  }

  function tryResolvePair(id1, id2, silent) {
    var c1 = findClauseById(id1), c2 = findClauseById(id2);
    if (!c1 || !c2) return false;
    var resList = resolveClauses(c1.lits, c2.lits);
    if (!resList.length) {
      if (!silent) {
        S.logMsg = "❌ Nie można zrezolwować " + id1 + " z " + id2 + " — brak dopełniających się literałów (np. P i ¬P), które dałoby się zunifikować.";
        S.logType = "err";
      }
      return false;
    }
    var nonTaut = resList.filter(function(r){ return !r.isTautology; });
    if (!nonTaut.length) {
      if (!silent) {
        S.logMsg = "⚠️ Rezolwenta " + id1 + " i " + id2 + " jest tautologią (zawiera jednocześnie P i ¬P) — nie wnosi nowej informacji do dowodu.";
        S.logType = "warn";
      }
      return false;
    }
    // Wybierz pierwsza nienależącą jeszcze do puli (albo klauzule pusta)
    var existingKeys = {};
    S.pool.forEach(function(c){ existingKeys[canonicalClauseKey(c.lits)] = c.id; });
    var chosen = null;
    for (var k = 0; k < nonTaut.length; k++) {
      if (nonTaut[k].lits.length === 0) { chosen = nonTaut[k]; break; }
      if (!existingKeys[canonicalClauseKey(nonTaut[k].lits)]) { chosen = nonTaut[k]; break; }
    }
    if (!chosen) {
      var dupId = existingKeys[canonicalClauseKey(nonTaut[0].lits)];
      if (!silent) {
        S.logMsg = "ℹ️ Taka rezolwenta już istnieje w bazie jako " + dupId + " (" + formatClause(nonTaut[0].lits) + ").";
        S.logType = "warn";
      }
      return false;
    }
    var rid = nextResId();
    var txt = formatClause(chosen.lits);
    S.pool.push({
      id: rid, lits: chosen.lits, text: txt, role: "res",
      src: id1 + " + " + id2, p1: id1, p2: id2,
      mguText: chosen.mguText, lit1: chosen.lit1, lit2: chosen.lit2
    });
    S.hintPair = null;
    if (chosen.lits.length === 0) {
      S.emptyId = rid;
      if (!silent) {
        S.logMsg = "🎉 BINGO! " + rid + " = □ (klauzula pusta — SPRZECZNOŚĆ!) z " + id1 + " i " + id2 +
          (chosen.mguText !== "∅" ? " przy unifikacji " + chosen.mguText : "") + "!";
        S.logType = "ok";
      }
    } else if (!silent) {
      S.logMsg = "✔ Dodano " + rid + ": " + txt + "   (z " + id1 + " i " + id2 + ", skrócono " +
        chosen.lit1 + " z " + chosen.lit2 + (chosen.mguText !== "∅" ? ", MGU = " + chosen.mguText : "") + ").";
      S.logType = "ok";
    }
    return true;
  }

  function detectTask3Path() {
    if (!S.emptyId || !S.prob || S.prob.taskId !== 3) return "";
    // Przesledz przodkow S.emptyId
    var anc = {}, q = [S.emptyId];
    while (q.length) {
      var id = q.pop();
      if (anc[id]) continue;
      anc[id] = true;
      var c = findClauseById(id);
      if (c && c.p1) q.push(c.p1);
      if (c && c.p2) q.push(c.p2);
    }
    if (anc["C6"] || anc["C4"]) return "Ścieżka 1 (katastrofa / erupcja)";
    if (anc["C5"] || anc["C8"]) return "Ścieżka 2 (limit wieku)";
    return "poprawna ścieżka";
  }

  function applyRefProof(steps) {
    initPool(S.prob);
    for (var i = 0; i < steps.length; i++) {
      tryResolvePair(steps[i][0], steps[i][1], true);
    }
    S.logMsg = "👁 Wyświetlono przykładowy dowód rezolucyjny (" + steps.length + " kroków → □).";
    S.logType = "ok";
  }

  function findHintPair() {
    if (S.emptyId) return null;
    // Przejdz referencyjna sciezke i znajdz pierwsza pare, ktorej wynik jeszcze nie istnieje w S.pool
    var steps = S.prob.refSteps;
    // Symuluj kroki referencyjne na kopii, zeby mapowac kanoniczne klucze
    var sim = S.prob.clauses.map(function(c){ return { id: c.id, lits: parseClause(c.text) }; });
    function simFind(id){ for (var i=0;i<sim.length;i++) if(sim[i].id===id) return sim[i]; return null; }
    var curMap = {};
    S.pool.forEach(function(c){ curMap[canonicalClauseKey(c.lits)] = c.id; });
    for (var s = 0; s < steps.length; s++) {
      var a = simFind(steps[s][0]), b = simFind(steps[s][1]);
      if (!a || !b) break;
      var res = resolveClauses(a.lits, b.lits).filter(function(r){ return !r.isTautology; })[0];
      if (!res) break;
      var simId = "R" + (s + 1);
      sim.push({ id: simId, lits: res.lits });
      var targetKey = canonicalClauseKey(res.lits);
      if (!curMap[targetKey]) {
        var realA = curMap[canonicalClauseKey(a.lits)];
        var realB = curMap[canonicalClauseKey(b.lits)];
        if (realA && realB) return [realA, realB];
      }
    }
    return null;
  }

  // Rysowanie drzewa rezolucji w SVG
  function buildProofTreeSvg() {
    var derived = S.pool.filter(function(c){ return c.role === "res"; });
    if (!derived.length) return "";

    // Jesli mamy □, pokazuj wylacznie istotne drzewo przodkow □; w przeciwnym razie wszystkie wyprowadzone
    var keep = {};
    if (S.emptyId) {
      var stack = [S.emptyId];
      while (stack.length) {
        var id = stack.pop();
        if (keep[id]) continue;
        keep[id] = true;
        var node = findClauseById(id);
        if (node && node.p1) stack.push(node.p1);
        if (node && node.p2) stack.push(node.p2);
      }
    } else {
      derived.forEach(function(d){
        keep[d.id] = true;
        if (d.p1) keep[d.p1] = true;
        if (d.p2) keep[d.p2] = true;
      });
    }

    var nodes = S.pool.filter(function(c){ return keep[c.id]; });
    // Wyznacz warstwy (depth: 0 dla bazowych, max(p1,p2)+1 dla rezolwent)
    var depth = {};
    nodes.forEach(function(n){ depth[n.id] = 0; });
    for (var pass = 0; pass < nodes.length; pass++) {
      nodes.forEach(function(n){
        if (n.p1 && n.p2 && keep[n.p1] && keep[n.p2]) {
          depth[n.id] = Math.max(depth[n.p1], depth[n.p2]) + 1;
        }
      });
    }
    var layers = {};
    var maxLayer = 0;
    nodes.forEach(function(n){
      var d = depth[n.id];
      if (d > maxLayer) maxLayer = d;
      if (!layers[d]) layers[d] = [];
      layers[d].push(n);
    });

    var W = 940, rowH = 74, padY = 34;
    var H = padY * 2 + (maxLayer + 1) * rowH - 18;
    var pos = {};
    for (var d = 0; d <= maxLayer; d++) {
      var arr = layers[d] || [];
      var stepX = W / (arr.length + 1);
      arr.forEach(function(n, idx){
        pos[n.id] = { x: stepX * (idx + 1), y: padY + d * rowH, node: n };
      });
    }

    var edgesSvg = "";
    nodes.forEach(function(n){
      if (!n.p1 || !n.p2 || !pos[n.p1] || !pos[n.p2]) return;
      var p1 = pos[n.p1], p2 = pos[n.p2], cur = pos[n.id];
      var col = n.lits.length === 0 ? "#2f9e44" : "#1971c2";
      edgesSvg += "<line x1='" + p1.x + "' y1='" + (p1.y + 18) + "' x2='" + cur.x + "' y2='" + (cur.y - 18) + "' stroke='" + col + "' stroke-width='1.7' opacity='0.85'/>";
      edgesSvg += "<line x1='" + p2.x + "' y1='" + (p2.y + 18) + "' x2='" + cur.x + "' y2='" + (cur.y - 18) + "' stroke='" + col + "' stroke-width='1.7' opacity='0.85'/>";
      if (n.mguText && n.mguText !== "∅") {
        var mx = (p1.x + p2.x + cur.x * 2) / 4;
        var my = (Math.max(p1.y, p2.y) + cur.y) / 2;
        var tw = Math.max(46, n.mguText.length * 6.3 + 10);
        edgesSvg += "<rect x='" + (mx - tw / 2) + "' y='" + (my - 9) + "' width='" + tw + "' height='18' rx='5' fill='#e7f5ff' stroke='#74c0fc' stroke-width='1'/>";
        edgesSvg += "<text x='" + mx + "' y='" + (my + 3.5) + "' text-anchor='middle' font-size='10.5' font-weight='700' fill='#1864ab'>" + escHtml(n.mguText) + "</text>";
      }
    });

    var nodesSvg = "";
    nodes.forEach(function(n){
      var p = pos[n.id];
      var isEmpty = n.lits.length === 0;
      var isNt = n.role === "nt";
      var isRes = n.role === "res";
      var fill = isEmpty ? "#ebfbee" : (isNt ? "#fff4e6" : (isRes ? "#e7f5ff" : "#f8f9fa"));
      var stroke = isEmpty ? "#2f9e44" : (isNt ? "#e8590c" : (isRes ? "#1971c2" : "#868e96"));
      var lbl = isEmpty ? "□  (SPRZECZNOŚĆ · QED ✔)" : n.text;
      if (lbl.length > 36) lbl = lbl.slice(0, 34) + "…";
      var bw = Math.min(255, Math.max(96, lbl.length * 6.4 + 22));
      nodesSvg += "<g>";
      nodesSvg += "<rect x='" + (p.x - bw / 2) + "' y='" + (p.y - 18) + "' width='" + bw + "' height='36' rx='7' fill='" + fill + "' stroke='" + stroke + "' stroke-width='" + (isEmpty ? 2.4 : 1.6) + "'/>";
      nodesSvg += "<text x='" + p.x + "' y='" + (p.y - 4) + "' text-anchor='middle' font-size='10' font-weight='700' fill='" + stroke + "'>" + escHtml(n.id + (isRes ? " (" + n.src + ")" : "")) + "</text>";
      nodesSvg += "<text x='" + p.x + "' y='" + (p.y + 11) + "' text-anchor='middle' font-size='11' font-weight='700' fill='#212529'>" + escHtml(lbl) + "</text>";
      nodesSvg += "</g>";
    });

    return "<div class='res-tree-wrap'><div style='font-size:12px;font-weight:700;color:#495057;margin-bottom:4px'>" +
      (S.emptyId ? "🌳 Drzewo dowodu rezolucyjnego (od aksjomatów i NT do klauzuli pustej □):" : "🌱 Bieżący graf wyprowadzonych rezolwent:") +
      "</div><svg viewBox='0 0 " + W + " " + H + "' style='width:100%;height:auto;max-height:420px;display:block;background:#fff;border:1px solid #dee2e6;border-radius:6px'>" +
      edgesSvg + nodesSvg + "</svg></div>";
  }

  function newSet(seed) {
    S.seed = Math.max(0, Math.floor(seed)) || 0;
    $(".res-seed").value = S.seed;
    var forcedTask = parseInt($(".res-task-sel").value, 10) || 1;
    var useBase = ($(".res-preset").value === "base");
    S.prob = generateProblem(S.seed, S.mode, forcedTask, useBase);
    S.ans = { q1a: null, q1b: null, q2a: null, q2b: null, extra: null };
    S.checked = false;
    S.reveal = false;
    S.revealAltPath = false;
    S.results = null;
    initPool(S.prob);
    $(".res-show").textContent = "👁 Pokaż rozwiązanie";
    $(".res-note").textContent = "";
    render();
  }

  function renderOptionList(qKey, qObj, disabled) {
    var cur = S.ans[qKey];
    var html = "<div class='res-olist'>";
    qObj.opts.forEach(function(o, idx){
      var on = (cur === idx);
      html += "<button type='button' class='res-opt" + (on ? " res-opt-on" : "") + "' data-q='" + qKey + "' data-idx='" + idx + "'" + (disabled ? " disabled" : "") + ">" +
        "<span class='res-dot'></span><span><code>" + escHtml(o.t) + "</code></span></button>";
    });
    html += "</div>";
    return html;
  }

  function render() {
    var P = S.prob;
    var dis = locked();

    root.querySelectorAll(".res-mode button").forEach(function(b){
      b.classList.toggle("res-on", b.getAttribute("data-mode") === S.mode);
    });
    $(".res-pg-controls").style.display = exam() ? "none" : "flex";
    $(".res-show").style.display = exam() ? "none" : "";
    var catWrap = $(".res-cat-wrap");
    if (catWrap) catWrap.style.display = exam() ? "none" : "";

    $(".res-rule").innerHTML = exam()
      ? "📏 <b>Tryb Egzamin (zasada 3 buziek 😀 = 3 pkt):</b> Na podstawie numeru zestawu program losuje <b>1 z 3 problemów z listy lab4.pdf</b> w izomorficznym wariancie i dzieli go na <b>3 kroki</b>: (1) Formalizacja FOPL + luka w wiedzy, (2) CNF + Negacja Tezy, (3) Interaktywny dowód rezolucyjny do □. 🔒 Odpowiedzi <b>zatwierdzasz raz</b> — po zatwierdzeniu zobaczysz wynik (0–3 pkt) i pełną diagnozę. Kolejna próba = <b>🎲 Nowy zestaw</b>."
      : "🔓 <b>Tryb Plac zabaw (wszystkie 3 zadania + pełna baza lab4.pdf):</b> Możesz wybrać dowolne z <b>3 zadań</b>, przełączyć między <b>📌 Wersją bazową z lab4.pdf</b> a <b>🎲 Wariantem losowym</b>, korzystać z <b>💡 Podpowiedzi kroku rezolucji</b>, sprawdzać wielokrotnie i rozwinąć pełne opracowanie na dole.";

    $(".res-info").innerHTML =
      "<b>" + escHtml(P.title) + "</b>" +
      "<span class='res-ibadge'>" + escHtml(P.worldName) + "</span>" +
      "<span class='res-ibadge' style='background:#1971c2'>Zestaw #" + S.seed + "</span>" +
      "<div class='res-story'>" +
        "<div style='font-weight:700;margin-bottom:3px;color:#212529'>📖 Treść problemu (Baza wiedzy):</div>" +
        P.story.map(function(line){ return "<div>" + escHtml(line) + "</div>"; }).join("") +
        "<div class='res-question'>🎯 <b>Cel:</b> " + escHtml(P.question) + "</div>" +
      "</div>";

    var r1 = S.results ? S.results[0] : null;
    var r2 = S.results ? S.results[1] : null;
    var r3 = S.results ? S.results[2] : null;

    var cardsHtml = "";

    // --- KROK 1 ---
    var c1Cls = "res-tcard" + (r1 ? (r1.ok ? " res-tok" : " res-tbad") : "");
    var sol1 = (S.reveal && !exam()) || (S.checked && r1 && !r1.ok);
    cardsHtml += "<div class='" + c1Cls + "' style='--c:#1971c2'>" +
      "<div class='res-thead'><span class='res-tnum' style='background:#1971c2'>Krok 1 / 3</span><b>Formalizacja w FOPL i brakujący aksjomat</b><span class='res-tag'>1 pkt 😀</span></div>" +
      "<div class='res-subbox'>" +
        "<div><b>1A.</b> " + escHtml(P.q1a.prompt) + "</div>" +
        renderOptionList("q1a", P.q1a, dis) +
        "<div style='margin-top:9px;padding-top:7px;border-top:1px dashed #dee2e6'><b>1B.</b> " + escHtml(P.q1b.prompt) + "</div>" +
        renderOptionList("q1b", P.q1b, dis) +
      "</div>" +
      (r1 ? "<div class='res-tres'><span class='res-face'>" + (r1.ok ? "😀" : "😢") + "</span><span>" + r1.msg + "</span></div>" : "") +
      (sol1 ? "<div class='res-sol'><b>Wzorcowe odpowiedzi (Krok 1):</b><br>• <b>1A:</b> <code>" + escHtml(P.q1a.opts.filter(function(o){return o.ok;})[0].t) + "</code> — " + escHtml(P.q1a.explain) + "<br>• <b>1B:</b> <code>" + escHtml(P.q1b.opts.filter(function(o){return o.ok;})[0].t) + "</code> — " + escHtml(P.q1b.explain) + "</div>" : "") +
    "</div>";

    // --- KROK 2 ---
    var c2Cls = "res-tcard" + (r2 ? (r2.ok ? " res-tok" : " res-tbad") : "");
    var sol2 = (S.reveal && !exam()) || (S.checked && r2 && !r2.ok);
    cardsHtml += "<div class='" + c2Cls + "' style='--c:#7048e8'>" +
      "<div class='res-thead'><span class='res-tnum' style='background:#7048e8'>Krok 2 / 3</span><b>Konwersja do postaci CNF i Zaprzeczenie Tezy (NT)</b><span class='res-tag'>1 pkt 😀</span></div>" +
      "<div class='res-subbox'>" +
        "<div><b>2A.</b> " + escHtml(P.q2a.prompt) + "</div>" +
        renderOptionList("q2a", P.q2a, dis) +
        "<div style='margin-top:9px;padding-top:7px;border-top:1px dashed #dee2e6'><b>2B.</b> " + escHtml(P.q2b.prompt) + "</div>" +
        renderOptionList("q2b", P.q2b, dis) +
      "</div>" +
      (r2 ? "<div class='res-tres'><span class='res-face'>" + (r2.ok ? "😀" : "😢") + "</span><span>" + r2.msg + "</span></div>" : "") +
      (sol2 ? "<div class='res-sol'><b>Wzorcowe odpowiedzi (Krok 2):</b><br>• <b>2A:</b> <code>" + escHtml(P.q2a.opts.filter(function(o){return o.ok;})[0].t) + "</code> — " + escHtml(P.q2a.explain) + "<br>• <b>2B:</b> <code>" + escHtml(P.q2b.opts.filter(function(o){return o.ok;})[0].t) + "</code> — " + escHtml(P.q2b.explain) + "</div>" : "") +
    "</div>";

    // --- KROK 3: INTERAKTYWNY SILNIK REZOLUCJI ---
    var c3Cls = "res-tcard" + (r3 ? (r3.ok ? " res-tok" : " res-tbad") : "");
    var sol3 = (S.reveal && !exam()) || (S.checked && r3 && !r3.ok);
    var resCount = S.pool.filter(function(c){ return c.role === "res"; }).length;

    var poolHtml = "<div class='res-pool'>";
    S.pool.forEach(function(c){
      var isSel = S.selected.indexOf(c.id) !== -1;
      var isHint = S.hintPair && S.hintPair.indexOf(c.id) !== -1;
      var isEmpty = (c.lits.length === 0);
      var cls = "res-clause res-role-" + c.role + (isSel ? " res-csel" : "") + (isHint ? " res-chint" : "") + (isEmpty ? " res-cempty" : "");
      poolHtml += "<button type='button' class='" + cls + "' data-cid='" + escHtml(c.id) + "'" + (dis ? " disabled" : "") + ">" +
        "<span class='res-cid'>" + escHtml(c.id) + "</span>" +
        "<span class='res-ctxt'><code>" + escHtml(isEmpty ? "□ (SPRZECZNOŚĆ · QED ✔)" : c.text) + "</code></span>" +
        "<span class='res-csrc'>" + escHtml(c.src + (c.mguText && c.mguText !== "∅" ? " · " + c.mguText : "")) + "</span>" +
      "</button>";
    });
    poolHtml += "</div>";

    var extraHtml = "";
    if (P.extraQ) {
      extraHtml = "<div class='res-extra-q'><div><b>Dodatkowe pytanie do Kroku 3:</b> " + escHtml(P.extraQ.prompt) + "</div><div class='res-pills'>" +
        P.extraQ.choices.map(function(ch){
          var on = (S.ans.extra === ch);
          return "<button type='button' class='res-pill" + (on ? " res-pill-on" : "") + "' data-extra='" + escHtml(ch) + "'" + (dis ? " disabled" : "") + ">" + escHtml(ch) + "</button>";
        }).join("") + "</div></div>";
    }

    var toolbarHtml = "<div class='res-toolbar'>" +
      "<button type='button' class='res-undo'" + (dis || resCount === 0 ? " disabled" : "") + ">↩ Cofnij ostatni krok</button>" +
      "<button type='button' class='res-reset-proof'" + (dis || resCount === 0 ? " disabled" : "") + ">🗑 Resetuj dowód</button>" +
      (!exam() ? "<button type='button' class='res-hint'" + (S.emptyId ? " disabled" : "") + ">💡 Podpowiedź kolejnej pary</button>" : "") +
      (!exam() && P.altRefSteps ? "<button type='button' class='res-alt-path'>🔄 Zastosuj " + (S.revealAltPath ? "Ścieżkę 1 (katastrofa)" : "Ścieżkę 2 (limit wieku)") + "</button>" : "") +
      "<span class='res-status-badge" + (S.emptyId ? " res-status-ok" : "") + "'>" +
        (S.emptyId ? "✔ Wyprowadzono □ (" + resCount + " kroków)" : "Kroków rezolucji: " + resCount + " · Cel: □") +
      "</span>" +
    "</div>";

    var logCls = "res-log res-log-" + S.logType;
    var refSummaryHtml = "";
    if (sol3) {
      var refLines = P.refSteps.map(function(st, i){ return (i+1) + ". " + st[0] + " + " + st[1] + " → R" + (i+1); }).join("  →  ");
      refSummaryHtml = "<div class='res-sol'><b>Wzorcowa sekwencja rezolucji:</b> <code>" + escHtml(refLines) + " (= □)</code>" +
        (P.altRefSteps ? "<br><b>Drugi niezależny dowód:</b> <code>" + escHtml(P.altRefSteps.map(function(st, i){ return (i+1) + ". " + st[0] + " + " + st[1] + " → R" + (i+1); }).join("  →  ")) + " (= □)</code>" : "") +
        (P.extraQ ? "<br><b>Pytanie dodatkowe:</b> <b>" + escHtml(P.extraQ.answer) + "</b> — " + escHtml(P.extraQ.explain) : "") +
        "</div>";
    }

    cardsHtml += "<div class='" + c3Cls + "' style='--c:#2f9e44'>" +
      "<div class='res-thead'><span class='res-tnum' style='background:#2f9e44'>Krok 3 / 3</span><b>Interaktywny dowód metodą rezolucji (wyprowadź □!)</b><span class='res-tag'>1 pkt 😀</span></div>" +
      "<div class='res-subbox'>" +
        "<div style='font-size:12.8px;color:#343a40;margin-bottom:6px'>Klikaj pary klauzul (bazowe <b>C…</b>, zaprzeczenie tezy <b>NT…</b> oraz wyprowadzone rezolwenty <b>R…</b>). Silnik sam wyliczy najogólniejszy unifikator (MGU) i narysuje drzewo dowodu!</div>" +
        poolHtml +
        "<div class='" + logCls + "'>" + escHtml(S.logMsg) + "</div>" +
        toolbarHtml +
        buildProofTreeSvg() +
        extraHtml +
      "</div>" +
      (r3 ? "<div class='res-tres'><span class='res-face'>" + (r3.ok ? "😀" : "😢") + "</span><span>" + r3.msg + "</span></div>" : "") +
      refSummaryHtml +
    "</div>";

    $(".res-tasks").innerHTML = cardsHtml;

    // Bind events inside rendered tasks
    root.querySelectorAll(".res-opt").forEach(function(b){
      b.addEventListener("click", function(){
        if (locked()) return;
        S.ans[b.getAttribute("data-q")] = parseInt(b.getAttribute("data-idx"), 10);
        if (!exam()) S.results = null;
        render();
      });
    });
    root.querySelectorAll(".res-pill").forEach(function(b){
      b.addEventListener("click", function(){
        if (locked()) return;
        S.ans.extra = b.getAttribute("data-extra");
        if (!exam()) S.results = null;
        render();
      });
    });
    root.querySelectorAll(".res-clause").forEach(function(b){
      b.addEventListener("click", function(){
        if (locked()) return;
        var cid = b.getAttribute("data-cid");
        if (S.selected.length === 0) {
          S.selected = [cid];
          S.logMsg = "Wybrano klauzulę " + cid + ". Kliknij drugą klauzulę, aby wykonać z nią rezolucję (lub kliknij ponownie " + cid + ", aby odznaczyć).";
          S.logType = "info";
        } else if (S.selected[0] === cid) {
          S.selected = [];
          S.logMsg = "Odznaczono klauzulę " + cid + ".";
          S.logType = "info";
        } else {
          var first = S.selected[0];
          S.selected = [];
          tryResolvePair(first, cid, false);
          if (!exam()) S.results = null;
        }
        render();
      });
    });

    var undoBtn = $(".res-undo");
    if (undoBtn) undoBtn.addEventListener("click", function(){
      if (locked()) return;
      for (var i = S.pool.length - 1; i >= 0; i--) {
        if (S.pool[i].role === "res") {
          var rem = S.pool.pop();
          if (rem.id === S.emptyId) S.emptyId = null;
          S.selected = [];
          S.logMsg = "↩ Cofnięto krok " + rem.id + ".";
          S.logType = "info";
          if (!exam()) S.results = null;
          break;
        }
      }
      render();
    });
    var rstBtn = $(".res-reset-proof");
    if (rstBtn) rstBtn.addEventListener("click", function(){
      if (locked()) return;
      initPool(S.prob);
      if (!exam()) S.results = null;
      render();
    });
    var hintBtn = $(".res-hint");
    if (hintBtn) hintBtn.addEventListener("click", function(){
      var pair = findHintPair();
      if (pair) {
        S.hintPair = pair;
        S.logMsg = "💡 Podpowiedź: spróbuj połączyć podświetlone klauzule " + pair[0] + " oraz " + pair[1] + "!";
        S.logType = "info";
      } else {
        S.logMsg = "💡 Spróbuj cofnąć zbędny krok lub kliknąć „👁 Pokaż rozwiązanie”, aby zobaczyć wzorcową ścieżkę.";
        S.logType = "warn";
      }
      render();
    });
    var altBtn = $(".res-alt-path");
    if (altBtn) altBtn.addEventListener("click", function(){
      S.revealAltPath = !S.revealAltPath;
      applyRefProof(S.revealAltPath ? P.altRefSteps : P.refSteps);
      render();
    });

    // Przycisk zatwierdzania i podsumowanie
    var checkBtn = $(".res-check");
    if (exam()) {
      checkBtn.textContent = S.checked ? "🔒 Odpowiedzi zatwierdzone" : "🔒 Zatwierdź odpowiedzi";
      checkBtn.disabled = S.checked;
    } else {
      checkBtn.textContent = "✔ Sprawdź wszystkie 3 kroki";
      checkBtn.disabled = false;
    }

    if (S.results) {
      var pts = S.results.filter(function(r){ return r.ok; }).length;
      var faces = S.results.map(function(r){ return r.ok ? "😀" : "😢"; }).join(" ");
      $(".res-summary").innerHTML =
        "<b>Wynik: " + pts + " / 3 pkt</b> &nbsp;" + faces +
        (pts === 3 ? " — <b>Świetnie! Komplet 3 buziek (FOPL → CNF → Rezolucja □)!</b>" : "") +
        (exam() ? "<br><span style='font-size:12.5px;color:#495057'>Chcesz wylosować kolejne zadanie? Kliknij <b>🎲 Nowy zestaw</b>. Pełny wybór wszystkich 3 zadań i opracowanie bazy <code>lab4.pdf</code> znajdziesz w trybie <b>🔓 Plac zabaw</b>.</span>" : "");
    } else {
      $(".res-summary").innerHTML = "";
    }
  }

  function checkAll() {
    var P = S.prob;
    var missing = [];
    if (S.ans.q1a === null || S.ans.q1b === null) missing.push("Krok 1 (1A i 1B)");
    if (S.ans.q2a === null || S.ans.q2b === null) missing.push("Krok 2 (2A i 2B)");
    if (P.extraQ && S.ans.extra === null) missing.push("pytanie dodatkowe w Kroku 3");
    if (missing.length) {
      $(".res-note").textContent = "Uzupełnij przed sprawdzeniem: " + missing.join(", ") + ".";
      return;
    }
    $(".res-note").textContent = "";

    // Krok 1
    var o1a = P.q1a.opts[S.ans.q1a], o1b = P.q1b.opts[S.ans.q1b];
    var ok1 = !!(o1a.ok && o1b.ok);
    var msg1 = ok1
      ? "Brawo! Poprawna formalizacja FOPL i trafnie zidentyfikowana luka w bazie wiedzy."
      : (!o1a.ok ? "<b>Błąd w 1A:</b> " + escHtml(o1a.why) + " " : "<b>1A ✔</b>. ") +
        (!o1b.ok ? "<b>Błąd w 1B:</b> " + escHtml(o1b.why) : "<b>1B ✔</b>.");

    // Krok 2
    var o2a = P.q2a.opts[S.ans.q2a], o2b = P.q2b.opts[S.ans.q2b];
    var ok2 = !!(o2a.ok && o2b.ok);
    var msg2 = ok2
      ? "Doskonale! Bezbłędna konwersja do postaci CNF oraz poprawna negacja tezy NT."
      : (!o2a.ok ? "<b>Błąd w 2A:</b> " + escHtml(o2a.why) + " " : "<b>2A ✔</b>. ") +
        (!o2b.ok ? "<b>Błąd w 2B:</b> " + escHtml(o2b.why) : "<b>2B ✔</b>.");

    // Krok 3
    var gotEmpty = !!S.emptyId;
    var extraOk = !P.extraQ || (S.ans.extra === P.extraQ.answer);
    var ok3 = gotEmpty && extraOk;
    var pathInfo = (P.taskId === 3 && gotEmpty) ? " Wykorzystana ścieżka: <b>" + detectTask3Path() + "</b>." : "";
    var msg3 = ok3
      ? "Świetny dowód metodą rezolucji — wyprowadzono klauzulę pustą □ (sprzeczność)!" + pathInfo
      : (!gotEmpty ? "<b>Nie wyprowadzono jeszcze klauzuli pustej □</b> w silniku rezolucji. " : "<b>Dowód □ ✔</b>. ") +
        (!extraOk ? "<b>Błąd w pytaniu dodatkowym:</b> wybrano „" + escHtml(S.ans.extra) + "” (poprawnie: „" + escHtml(P.extraQ.answer) + "”)." : "");

    S.results = [{ ok: ok1, msg: msg1 }, { ok: ok2, msg: msg2 }, { ok: ok3, msg: msg3 }];
    S.checked = true;
    render();
  }

  function setMode(m) {
    if (S.mode === m) return;
    S.mode = m;
    newSet(S.seed);
  }

  $(".res-new").addEventListener("click", function(){ newSet(randomSeed()); });
  $(".res-seed").addEventListener("change", function(){ newSet(parseInt(this.value, 10) || 0); });
  $(".res-task-sel").addEventListener("change", function(){ newSet(S.seed); });
  $(".res-preset").addEventListener("change", function(){ newSet(S.seed); });
  $(".res-check").addEventListener("click", checkAll);
  $(".res-show").addEventListener("click", function(){
    if (exam()) return;
    S.reveal = !S.reveal;
    this.textContent = S.reveal ? "🙈 Ukryj rozwiązanie" : "👁 Pokaż rozwiązanie";
    if (S.reveal) {
      applyRefProof(S.prob.refSteps);
    }
    render();
  });
  root.querySelectorAll(".res-mode button").forEach(function(b){
    b.addEventListener("click", function(){ setMode(b.getAttribute("data-mode")); });
  });
  var catBtn = $(".res-cat-btn");
  if (catBtn) catBtn.addEventListener("click", function(){
    var body = $(".res-cat-body");
    var open = body.style.display !== "none";
    body.style.display = open ? "none" : "";
    catBtn.textContent = open
      ? "📚 Rozwiń pełne opracowanie bazowe lab4.pdf (Zadania 1, 2 i 3 — wszystkie formuły, CNF, rezolucje i przypis o „only”)"
      : "📕 Zwiń pełne opracowanie bazowe lab4.pdf";
  });

  newSet(CFG.seed);
"""


_RES_CSS = r"""
<style>
.res-card{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#212529;background:#ffffff;
  border:1px solid #ced4da;border-radius:10px;padding:14px 16px;max-width:1080px;font-size:13.5px;line-height:1.45}
.res-card *{box-sizing:border-box}
.res-card h4{margin:0;font-size:17px;color:#212529}
.res-top{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;justify-content:space-between;margin-bottom:8px}
.res-mode{display:inline-flex;border:1px solid #adb5bd;border-radius:8px;overflow:hidden}
.res-card .res-mode button{border:none;border-radius:0;background:#f8f9fa;color:#212529;padding:5px 12px;font-size:13.5px}
.res-card .res-mode button + button{border-left:1px solid #adb5bd}
.res-card .res-mode button.res-on{background:#343a40;color:#fff;font-weight:700}
.res-controls{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin-bottom:6px}
.res-pg-controls{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center}
.res-controls label{display:flex;gap:6px;align-items:center;font-weight:600;color:#212529}
.res-card select,.res-card input,.res-card button{font-size:13.2px;padding:4px 10px;border:1px solid #adb5bd;border-radius:6px;
  background:#f8f9fa;color:#212529;cursor:pointer}
.res-card select,.res-card input{background:#fff}
.res-card input.res-seed{width:95px}
.res-card button:hover:not(:disabled){background:#e9ecef}
.res-card button:disabled{opacity:0.5;cursor:default}
.res-rule{background:#f1f3f5;border-radius:6px;padding:7px 11px;margin:6px 0;color:#343a40;font-size:13px}
.res-info{background:#f8f9fa;border:1px solid #e9ecef;border-radius:7px;padding:9px 12px;margin:8px 0;font-size:13px}
.res-ibadge{display:inline-block;background:#343a40;color:#fff;font-weight:700;font-size:11.8px;padding:1px 8px;border-radius:10px;margin-left:6px}
.res-story{margin-top:6px;padding:7px 10px;background:#fff;border:1px solid #dee2e6;border-radius:6px;font-size:12.8px;line-height:1.5}
.res-question{margin-top:6px;padding-top:5px;border-top:1px dashed #ced4da;color:#1864ab}
.res-tasks{display:flex;flex-direction:column;gap:12px;margin-top:8px}
.res-tcard{border:2px solid #dee2e6;border-left:6px solid var(--c);border-radius:9px;padding:10px 12px;background:#fff}
.res-tcard.res-tok{border-color:#2f9e44;background:#ebfbee}
.res-tcard.res-tbad{border-color:#e03131;background:#fff5f5}
.res-thead{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;font-size:14.5px}
.res-tnum{color:#fff;font-size:12px;font-weight:700;padding:2px 8px;border-radius:6px}
.res-tag{margin-left:auto;font-size:11.5px;font-weight:700;color:#495057;background:#e9ecef;border-radius:10px;padding:2px 8px}
.res-subbox{background:#f8f9fa;border:1px solid #e9ecef;border-radius:7px;padding:9px 11px}
.res-olist{display:flex;flex-direction:column;gap:5px;margin-top:5px}
.res-card button.res-opt{display:flex;align-items:center;gap:8px;text-align:left;width:100%;padding:6px 10px;background:#fff;
  border:1.5px solid #ced4da;border-radius:7px;font-size:12.8px;line-height:1.35}
.res-card button.res-opt:hover:not(:disabled){background:#f1f3f5;border-color:#868e96}
.res-card button.res-opt.res-opt-on{background:#e7f5ff;border-color:#1971c2;font-weight:600}
.res-dot{width:13px;height:13px;border-radius:50%;border:2px solid #868e96;flex:none}
.res-opt-on .res-dot{border-color:#1971c2;background:#1971c2}
.res-pool{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px}
.res-card button.res-clause{display:flex;align-items:center;gap:7px;padding:5px 9px;border-radius:7px;border:1.5px solid #ced4da;
  background:#fff;font-size:12.4px;text-align:left;max-width:100%}
.res-card button.res-clause.res-role-nt{background:#fff4e6;border-color:#fd7e14}
.res-card button.res-clause.res-role-res{background:#e7f5ff;border-color:#4dabf7}
.res-card button.res-clause.res-cempty{background:#ebfbee;border-color:#2f9e44;border-width:2px;font-weight:700}
.res-card button.res-clause.res-csel{background:#212529;border-color:#212529;color:#fff}
.res-card button.res-clause.res-csel code,.res-card button.res-clause.res-csel .res-csrc{color:#fff}
.res-card button.res-clause.res-chint{box-shadow:0 0 0 3px #fcc419;border-color:#f08c00}
.res-cid{font-weight:800;font-size:11.5px;background:#343a40;color:#fff;padding:1px 6px;border-radius:5px;flex:none}
.res-role-nt .res-cid{background:#e8590c}
.res-role-res .res-cid{background:#1971c2}
.res-cempty .res-cid{background:#2f9e44}
.res-csrc{font-size:11px;color:#6c757d;margin-left:3px}
.res-log{border-radius:6px;padding:6px 10px;font-size:12.6px;margin-bottom:7px;border:1px solid #dee2e6}
.res-log-info{background:#f1f3f5;color:#343a40}
.res-log-ok{background:#ebfbee;border-color:#8ce99a;color:#2b8a3e;font-weight:600}
.res-log-warn{background:#fff9db;border-color:#ffd43b;color:#9c6500}
.res-log-err{background:#fff5f5;border-color:#ffa8a8;color:#c92a2a}
.res-toolbar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:8px}
.res-status-badge{margin-left:auto;font-size:12px;font-weight:700;padding:3px 10px;border-radius:12px;background:#e9ecef;color:#495057}
.res-status-badge.res-status-ok{background:#2f9e44;color:#fff}
.res-tree-wrap{margin-top:8px}
.res-extra-q{margin-top:9px;padding-top:8px;border-top:1px dashed #ced4da;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px}
.res-pills{display:flex;flex-wrap:wrap;gap:6px}
.res-card button.res-pill{padding:3px 12px;border-radius:14px;background:#fff;font-weight:600}
.res-card button.res-pill.res-pill-on{background:#212529;border-color:#212529;color:#fff}
.res-tres{margin-top:8px;display:flex;align-items:center;gap:8px;color:#212529;font-size:13px;background:#fff;padding:6px 8px;border-radius:6px;border:1px solid #dee2e6}
.res-face{font-size:24px;line-height:1;flex:none}
.res-sol{margin-top:6px;padding:7px 9px;background:#fff9db;border-left:4px solid #f08c00;border-radius:4px;color:#212529;font-size:12.5px}
.res-actions{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap;align-items:center}
.res-card button.res-check{background:#2f9e44;border-color:#2b8a3e;color:#fff;font-weight:700;padding:6px 14px}
.res-card button.res-check:hover:not(:disabled){background:#2b8a3e}
.res-note{color:#e8590c;min-height:18px;font-size:13px;margin-top:6px}
.res-summary{margin-top:6px;color:#212529;min-height:20px;font-size:13.5px}
.res-cat-wrap{margin-top:12px;padding-top:10px;border-top:1px solid #dee2e6}
.res-card button.res-cat-btn{width:100%;text-align:left;background:#f1f3f5;border:1px dashed #adb5bd;padding:6px 10px;font-size:12.6px;color:#212529;font-weight:600}
.res-cat-body{margin-top:8px;max-height:460px;overflow-y:auto;border:1px solid #ced4da;border-radius:7px;background:#fff;padding:10px}
.res-ctbl{width:100%;border-collapse:collapse;font-size:12px}
.res-ctbl th,.res-ctbl td{border:1px solid #dee2e6;padding:4px 6px;text-align:left;vertical-align:top}
.res-ctbl th{background:#e9ecef;font-weight:700}
</style>
"""


_RES_HTML = r"""
<div class="res-card" id="__ROOT__">
  <div class="res-top">
    <h4>⭐ Zadanie dodatkowe (Extra credit): FOPL → CNF → Rezolucja (Zadania 1–3, pełna pula)</h4>
    <div class="res-mode">
      <button type="button" data-mode="exam">📝 Egzamin (losowe Zad. 1–3 · 3 kroki)</button>
      <button type="button" data-mode="playground">🔓 Plac zabaw (Zad. 1–3 + pełna baza)</button>
    </div>
  </div>
  <div class="res-controls">
    <div class="res-pg-controls">
      <label>Zadanie: <select class="res-task-sel">
        <option value="1">Zadanie 1 (Markus i Cezar)</option>
        <option value="2">Zadanie 2 (Jan, Adam, Basia i orzeszki)</option>
        <option value="3">Zadanie 3 (Czy Markus żyje w 2026?)</option>
      </select></label>
      <label>Wariant: <select class="res-preset">
        <option value="base">📌 Wersja bazowa (lab4.pdf)</option>
        <option value="random">🎲 Wariant izomorficzny (z seed)</option>
      </select></label>
    </div>
    <label>Numer zestawu (seed): <input class="res-seed" type="number" min="0" step="1"></label>
    <button type="button" class="res-new">🎲 Nowy zestaw</button>
  </div>
  <div class="res-rule"></div>
  <div class="res-info"></div>
  <div class="res-tasks"></div>
  <div class="res-note"></div>
  <div class="res-actions">
    <button type="button" class="res-check">🔒 Zatwierdź odpowiedzi</button>
    <button type="button" class="res-show">👁 Pokaż rozwiązanie</button>
  </div>
  <div class="res-summary"></div>
  __CATALOG__
</div>
"""


def build_resolution_html(seed: int | None = None, mode: str = "exam") -> str:
    """Buduje samodzielny widget HTML/SVG/JS z 3-krokowym cwiczeniem FOPL -> CNF -> Rezolucja."""
    if mode not in MODES:
        raise ValueError(f"mode musi byc jednym z {MODES}")
    if seed is None:
        seed = random.randrange(100000)
    root = "res-" + uuid.uuid4().hex[:10]
    cfg = json.dumps({"seed": int(seed), "mode": mode})
    ui = _RES_UI_JS.replace("__ROOT__", root).replace("__CFG__", cfg)
    html = _RES_HTML.replace("__ROOT__", root).replace("__CATALOG__", _RES_CATALOG_HTML)
    return (
        _RES_CSS
        + html
        + "<script>(function(){\n"
        + _RES_LOGIC_JS
        + "\n"
        + ui
        + "\n})();</script>"
    )


def resolution_exercise(seed: int | None = None, mode: str = "exam"):
    """Wyswietla zaawansowane cwiczenie (Extra credit) z zadan 1-3 (pelna pula klauzul, XOR, Skolem):
    - mode='exam': na podstawie seed losuje 1 z 3 zadan (w izomorficznym wariancie) i ocenia 3 kroki (3 buzki 😀),
    - mode='playground': pozwala wybrac dowolne z 3 zadan (bazowe z lab4.pdf lub losowe) i rozwinac pelne opracowanie."""
    from IPython.display import HTML, display
    display(HTML(build_resolution_html(seed=seed, mode=mode)))


# --------------------------------------------------------------------------
# 4. Cwiczenie glowne (przystepne, 3 buzki 😀😀😀): Oryginalne Zadanie 3
#    "Czy Markus zyje w roku 2026?" podzielone na 3 czytelne kroki:
#      Krok 1 (1 pkt 😀): Formalizacja FOPL + brakujacy aksjomat smiertelnosci
#      Krok 2 (1 pkt 😀): Konwersja do CNF + zaprzeczenie tezy NT
#      Krok 3 (1 pkt 😀): 4-krokowy dowod rezolucyjny na wybranej sciezce (tylko 5 klauzul!)
#                         + pytanie "Na ile niezaleznych sposobow mozna to wykazac?"
# --------------------------------------------------------------------------
_Z3_LOGIC_AND_UI_JS = r"""
  var Z3_SKINS = [
    {
      isBase: true,
      worldName: "Markus i Pompeje (wersja bazowa z lab4.pdf)",
      hero: "Markus", city: "Pompeje", citizen: "Pompejańczyk",
      disasterGen: "wybuchu Wezuwiusza", disasterShort: "Erupcja Wezuwiusza",
      birth: 40, disYear: 79, maxAge: 150, nowYear: 2026
    },
    {
      worldName: "Lukrecjusz i Herkulanum (wariant z ziarna)",
      hero: "Lukrecjusz", city: "Herkulanum", citizen: "Herkulańczyk",
      disasterGen: "erupcji Wezuwiusza", disasterShort: "Erupcja Wezuwiusza",
      birth: 35, disYear: 79, maxAge: 140, nowYear: 2026
    },
    {
      worldName: "Oktawian i Stabie (wariant z ziarna)",
      hero: "Oktawian", city: "Stabie", citizen: "Stabianin",
      disasterGen: "wybuchu Wezuwiusza", disasterShort: "Wybuch Wezuwiusza",
      birth: 42, disYear: 79, maxAge: 130, nowYear: 2025
    },
    {
      worldName: "Helena i Helike (wariant z ziarna)",
      hero: "Helena", city: "Helike", citizen: "Helikijczyk",
      disasterGen: "trzęsienia ziemi i tsunami", disasterShort: "Trzęsienie w Helike",
      birth: 28, disYear: 62, maxAge: 120, nowYear: 2026
    },
    {
      worldName: "Kassandra i Antiochia (wariant z ziarna)",
      hero: "Kassandra", city: "Antiochia", citizen: "Antiocheńczyk",
      disasterGen: "wielkiego trzęsienia ziemi", disasterShort: "Katastrofa w Antiochii",
      birth: 54, disYear: 115, maxAge: 150, nowYear: 2026
    },
    {
      worldName: "Tytus i Korynt (wariant z ziarna)",
      hero: "Tytus", city: "Korynt", citizen: "Koryntyjczyk",
      disasterGen: "wielkiego pożaru i najazdu", disasterShort: "Zniszczenie Koryntu",
      birth: 18, disYear: 52, maxAge: 135, nowYear: 2026
    },
    {
      worldName: "Lidia i Syrakuzy (wariant z ziarna)",
      hero: "Lidia", city: "Syrakuzy", citizen: "Syrakuzanin",
      disasterGen: "oblężenia miasta", disasterShort: "Upadek Syrakuz",
      birth: 31, disYear: 68, maxAge: 145, nowYear: 2024
    }
  ];

  function generateZ3Problem(seed, mode, useBase) {
    var rng = mulberry32(seed * 6151 + 31337);
    var sk = (mode === "playground" && useBase) ? Z3_SKINS[0] : pick(rng, Z3_SKINS.slice(1));
    var H = sk.hero, Cit = sk.citizen;
    var B = sk.birth, D = sk.disYear, L = sk.maxAge, N = sk.nowYear;

    var story = [
      "1. " + H + " urodził(a) się w roku " + B + " n.e. (był(a) człowiekiem i mieszkańcem miasta " + sk.city + ").",
      "2. Miasto " + sk.city + " zostało zniszczone w wyniku " + sk.disasterGen + " w roku " + D + " n.e. — katastrofa zabiła wszystkich mieszkańców (" + Cit + ").",
      "3. Do tej pory żaden z ludzi nie żył dłużej niż " + L + " lat.",
      "4. Pytanie: Czy " + H + " żyje, jeżeli mamy rok " + N + "? Na ile niezależnych sposobów można to wykazać?"
    ];

    // Krok 1 (przystepny, 3 wyrazne opcje na podpunkt)
    var q1aPool = [
      {
        prompt: "Jak zapisujemy regułę z (2): „Katastrofa w roku " + D + " zabiła wszystkich mieszkańców (" + Cit + ")”?",
        opts: [
          { t: "∀x [" + Cit + "(x) ⇒ Zmarł(x, " + D + ")]", ok: true },
          { t: "∀x [" + Cit + "(x) ∧ Zmarł(x, " + D + ")]",
            why: "Pułapka ∀ z ∧! Taki zapis twierdziłby, że KAŻDY obiekt we Wszechświecie był mieszkańcem " + sk.city + "." },
          { t: "∃x [" + Cit + "(x) ∧ Zmarł(x, " + D + ")]",
            why: "Kwantyfikator ∃ mówi tylko o „jakimś jednym” mieszkańcu, a zginęli WSZYSCY mieszkańcy." }
        ],
        explain: "Kwantyfikator ogólny ∀x („wszyscy”) łączymy zawsze z implikacją ⇒: jeśli x był(a) mieszkańcem, to zmarł(a) w roku " + D + "."
      },
      {
        prompt: "Jak zapisujemy regułę z (3): „Żaden z ludzi nie żył dłużej niż " + L + " lat”?",
        opts: [
          { t: "∀x ∀t1 ∀t2 [Człowiek(x) ∧ Urodzony(x, t1) ∧ >(t2 − t1, " + L + ")] ⇒ ¬Żyje(x, t2)", ok: true },
          { t: "∀x ∀t1 ∀t2 [Człowiek(x) ∧ Urodzony(x, t1) ∧ >(t2 − t1, " + L + ")] ⇒ Żyje(x, t2)",
            why: "Brakuje negacji przy Żyje(x, t2) — taka reguła mówiłaby, że osoby starsze niż " + L + " lat ŻYJĄ!" },
          { t: "∀x ∀t1 ∀t2 [Człowiek(x) ∧ Urodzony(x, t1) ∧ >(t2 − t1, " + L + ") ∧ ¬Żyje(x, t2)]",
            why: "Brak implikacji ⇒! Koniunkcja pod ∀ twierdziłaby, że wszystko we Wszechświecie jest martwym człowiekiem." }
        ],
        explain: "Jeśli x jest człowiekiem, urodził się w roku t1 i minęło ponad " + L + " lat (t2 − t1 > " + L + "), to x nie żyje w roku t2."
      }
    ];
    var q1a = (mode === "playground" && useBase) ? q1aPool[0] : pick(rng, q1aPool);

    var q1b = {
      prompt: "Komputer nie wie sam z siebie, że śmierć jest nieodwracalna! Który brakujący aksjomat łączy Zmarł(x, t1) z ¬Żyje(x, t2)?",
      opts: [
        { t: "∀x ∀t1 ∀t2 [Zmarł(x, t1) ∧ >=(t2, t1)] ⇒ ¬Żyje(x, t2)", ok: true },
        { t: "∀x ∀t1 ∀t2 [Zmarł(x, t1) ∧ >=(t1, t2)] ⇒ ¬Żyje(x, t2)",
          why: "Odwrócona nierówność! >=(t1, t2) znaczy t2 ≤ t1, czyli że x nie żył PRZED rokiem swojej śmierci." },
        { t: "∀x ∀t1 ∀t2 [Zmarł(x, t1) ∧ >=(t2, t1)] ⇒ Żyje(x, t2)",
          why: "Brak negacji — wniosek musi brzmieć ¬Żyje(x, t2) (NIE żyje w roku t2)." }
      ],
      explain: "Jeśli x zmarł w roku t1, a rok t2 jest późniejszy lub równy t1 (>=(t2, t1)), to x nie żyje w roku t2 (¬Żyje(x, t2))."
    };

    // Krok 2 (przystepny CNF + NT jako pigulki)
    var q2aPool = [
      {
        prompt: "Zamień regułę katastrofy  ∀x [" + Cit + "(x) ⇒ Zmarł(x, " + D + ")]  na klauzulę CNF (pamiętaj: P ⇒ Q ≡ ¬P ∨ Q):",
        opts: [
          { t: "¬" + Cit + "(x) ∨ Zmarł(x, " + D + ")", ok: true },
          { t: Cit + "(x) ∨ ¬Zmarł(x, " + D + ")",
            why: "Zanegowany następnik zamiast poprzednika! W P ⇒ Q ≡ ¬P ∨ Q negujemy LEWĄ stronę." },
          { t: "¬" + Cit + "(x) ∧ Zmarł(x, " + D + ")",
            why: "Klauzula CNF jest zawsze ALTERNATYWĄ (∨) literałów, nigdy koniunkcją (∧)!" }
        ],
        explain: "P ⇒ Q ≡ ¬P ∨ Q oraz opuszczenie domyślnego ∀x daje prostą klauzulę: ¬" + Cit + "(x) ∨ Zmarł(x, " + D + ")."
      },
      {
        prompt: "Zamień aksjomat śmiertelności  ∀x ∀t1 ∀t2 [Zmarł(x, t1) ∧ >=(t2, t1)] ⇒ ¬Żyje(x, t2)  na klauzulę CNF:",
        opts: [
          { t: "¬Zmarł(x, t1) ∨ ¬>=(t2, t1) ∨ ¬Żyje(x, t2)", ok: true },
          { t: "¬Zmarł(x, t1) ∧ ¬>=(t2, t1) ∨ ¬Żyje(x, t2)",
            why: "Prawo De Morgana: ¬(A ∧ B) zamienia spójnik ∧ na ∨!" },
          { t: "¬Zmarł(x, t1) ∨ ¬>=(t2, t1) ∨ Żyje(x, t2)",
            why: "Następnik ¬Żyje(x, t2) zachowuje swoją negację!" }
        ],
        explain: "Eliminacja ⇒ daje ¬(Zmarł ∧ >=) ∨ ¬Żyje, a De Morgan zamienia ∧ na ∨: ¬Zmarł(x, t1) ∨ ¬>=(t2, t1) ∨ ¬Żyje(x, t2)."
      }
    ];
    var q2a = (mode === "playground" && useBase) ? q2aPool[0] : pick(rng, q2aPool);

    var q2b = {
      prompt: "Aby udowodnić tezę T = ¬Żyje(" + H + ", " + N + ") metodą rezolucji NIE WPROST, jaką klauzulę NT (zaprzeczenie tezy) dopisujemy?",
      opts: shuffle(rng, [
        { t: "Żyje(" + H + ", " + N + ")", ok: true },
        { t: "¬Żyje(" + H + ", " + N + ")", why: "To sama teza T! W dowodzie nie wprost musimy ją ZAPRZECZYĆ (¬¬Żyje ≡ Żyje)." },
        { t: "Zmarł(" + H + ", " + N + ")", why: "Zaprzeczeniem „nie żyje w roku " + N + "” jest po prostu „żyje w roku " + N + "” — Żyje(" + H + ", " + N + ")." }
      ]),
      explain: "Teza brzmi T = ¬Żyje(" + H + ", " + N + "), więc jej zaprzeczenie to NT = ¬T = Żyje(" + H + ", " + N + ")."
    };

    // Dwie czyste, odseparowane 5-klauzulowe pule dla Kroku 3!
    var paths = {
      eruption: {
        key: "eruption",
        label: "🌋 Ścieżka 1: " + sk.disasterShort + " (rok " + D + ")",
        shortDesc: "5 klauzul · 4 kroki do □ (przez fakt, że " + H + " zginął/zginęła w roku " + D + ")",
        clauses: [
          { id: "NT", text: "Żyje(" + H + ", " + N + ")", role: "nt", src: "negacja tezy (założenie nie wprost)" },
          { id: "A1", text: "¬Zmarł(x, t1) ∨ ¬>=(t2, t1) ∨ ¬Żyje(x, t2)", role: "kb", src: "kto zmarł, ten nie żyje później" },
          { id: "A2", text: ">=(" + N + ", " + D + ")", role: "kb", src: "arytmetyka: " + N + " ≥ " + D },
          { id: "A3", text: "¬" + Cit + "(x) ∨ Zmarł(x, " + D + ")", role: "kb", src: "katastrofa zabiła mieszkańców" },
          { id: "A4", text: Cit + "(" + H + ")", role: "kb", src: H + " mieszkał(a) w " + sk.city }
        ],
        refSteps: [["NT", "A1"], ["R1", "A2"], ["R2", "A3"], ["R3", "A4"]]
      },
      age: {
        key: "age",
        label: "⏳ Ścieżka 2: Limit wieku (> " + L + " lat)",
        shortDesc: "5 klauzul · 4 kroki do □ (przez fakt, że " + N + " − " + B + " = " + (N - B) + " > " + L + " lat)",
        clauses: [
          { id: "NT", text: "Żyje(" + H + ", " + N + ")", role: "nt", src: "negacja tezy (założenie nie wprost)" },
          { id: "B1", text: "¬Człowiek(x) ∨ ¬Urodzony(x, t1) ∨ ¬>(t2 − t1, " + L + ") ∨ ¬Żyje(x, t2)", role: "kb", src: "nikt nie żył dłużej niż " + L + " lat" },
          { id: "B2", text: "Człowiek(" + H + ")", role: "kb", src: H + " jest człowiekiem" },
          { id: "B3", text: "Urodzony(" + H + ", " + B + ")", role: "kb", src: H + " urodził(a) się w " + B + " r." },
          { id: "B4", text: ">(" + N + " − " + B + ", " + L + ")", role: "kb", src: "arytmetyka: " + (N - B) + " > " + L }
        ],
        refSteps: [["NT", "B1"], ["R1", "B2"], ["R2", "B3"], ["R3", "B4"]]
      }
    };

    return {
      hero: H, city: sk.city, birth: B, disYear: D, maxAge: L, nowYear: N,
      worldName: sk.worldName,
      story: story,
      q1a: { prompt: q1a.prompt, opts: shuffle(rng, q1a.opts), explain: q1a.explain },
      q1b: { prompt: q1b.prompt, opts: shuffle(rng, q1b.opts), explain: q1b.explain },
      q2a: { prompt: q2a.prompt, opts: shuffle(rng, q2a.opts), explain: q2a.explain },
      q2b: q2b,
      paths: paths,
      waysExplain: "Istnieją dokładnie 2 niezależne dowody: (1) katastrofa w roku " + D + " + reguła śmiertelności, ORAZ (2) limit wieku (" + N + " − " + B + " = " + (N - B) + " > " + L + " lat)."
    };
  }

  // --- UI kontrolera dla Zadania 3 ---
  var root = document.getElementById("__ROOT__");
  if (!root) return;
  var CFG = __CFG__;
  function $(q) { return root.querySelector(q); }

  var Z = {
    mode: CFG.mode,
    seed: CFG.seed,
    prob: null,
    activePath: "eruption",
    ans: { q1a: null, q1b: null, q2a: null, q2b: null, ways: null },
    pool: [],
    selected: [],
    logMsg: "",
    logType: "info",
    hintPair: null,
    emptyId: null,
    solvedPaths: {},
    checked: false,
    reveal: false,
    results: null
  };

  function exam() { return Z.mode === "exam"; }
  function locked() { return exam() && Z.checked; }
  function curPathObj() { return Z.prob.paths[Z.activePath]; }

  function initZ3Pool() {
    var po = curPathObj();
    Z.pool = po.clauses.map(function(c){
      return {
        id: c.id, lits: parseClause(c.text), text: c.text,
        role: c.role, src: c.src, p1: null, p2: null, mguText: "", lit1: "", lit2: ""
      };
    });
    Z.selected = [];
    Z.hintPair = null;
    Z.emptyId = null;
    Z.logMsg = "Kliknij DWA kafelki z pasującymi przeciwnymi literałami (np. Żyje i ¬Żyje), aby w 4 krokach dojść do □!";
    Z.logType = "info";
  }

  function findZ3(id) {
    for (var i = 0; i < Z.pool.length; i++) if (Z.pool[i].id === id) return Z.pool[i];
    return null;
  }

  function nextZ3ResId() {
    var n = 1;
    Z.pool.forEach(function(c){ if (c.role === "res") n++; });
    return "R" + n;
  }

  function tryZ3Resolve(id1, id2, silent) {
    var c1 = findZ3(id1), c2 = findZ3(id2);
    if (!c1 || !c2) return false;
    var resList = resolveClauses(c1.lits, c2.lits).filter(function(r){ return !r.isTautology; });
    if (!resList.length) {
      if (!silent) {
        Z.logMsg = "❌ Klauzule " + id1 + " i " + id2 + " nie mają pary przeciwnych literałów (np. P i ¬P). Spróbuj innej pary!";
        Z.logType = "err";
      }
      return false;
    }
    var existing = {};
    Z.pool.forEach(function(c){ existing[canonicalClauseKey(c.lits)] = c.id; });
    var chosen = null;
    for (var k = 0; k < resList.length; k++) {
      if (resList[k].lits.length === 0 || !existing[canonicalClauseKey(resList[k].lits)]) {
        chosen = resList[k]; break;
      }
    }
    if (!chosen) {
      if (!silent) {
        Z.logMsg = "ℹ️ Ta rezolwenta już znajduje się powyżej (" + existing[canonicalClauseKey(resList[0].lits)] + ").";
        Z.logType = "warn";
      }
      return false;
    }
    var rid = nextZ3ResId();
    var txt = formatClause(chosen.lits);
    Z.pool.push({
      id: rid, lits: chosen.lits, text: txt, role: "res",
      src: id1 + " + " + id2, p1: id1, p2: id2,
      mguText: chosen.mguText, lit1: chosen.lit1, lit2: chosen.lit2
    });
    Z.hintPair = null;
    if (chosen.lits.length === 0) {
      Z.emptyId = rid;
      Z.solvedPaths[Z.activePath] = true;
      if (!silent) {
        Z.logMsg = "🎉 BRAWO! " + rid + " = □ (SPRZECZNOŚĆ · QED ✔) — ścieżka udowodniona!";
        Z.logType = "ok";
      }
    } else if (!silent) {
      Z.logMsg = "✔ Powstało " + rid + ": " + txt + "   (skrócono " + chosen.lit1 + " z " + chosen.lit2 +
        (chosen.mguText !== "∅" ? ", unifikacja " + chosen.mguText : "") + ").";
      Z.logType = "ok";
    }
    return true;
  }

  function findZ3Hint() {
    if (Z.emptyId) return null;
    var po = curPathObj();
    var sim = po.clauses.map(function(c){ return { id: c.id, lits: parseClause(c.text) }; });
    function sFind(id){ for (var i=0;i<sim.length;i++) if(sim[i].id===id) return sim[i]; return null; }
    var curMap = {};
    Z.pool.forEach(function(c){ curMap[canonicalClauseKey(c.lits)] = c.id; });
    for (var s = 0; s < po.refSteps.length; s++) {
      var a = sFind(po.refSteps[s][0]), b = sFind(po.refSteps[s][1]);
      var res = resolveClauses(a.lits, b.lits).filter(function(r){ return !r.isTautology; })[0];
      sim.push({ id: "R" + (s + 1), lits: res.lits });
      if (!curMap[canonicalClauseKey(res.lits)]) {
        var rA = curMap[canonicalClauseKey(a.lits)], rB = curMap[canonicalClauseKey(b.lits)];
        if (rA && rB) return [rA, rB];
      }
    }
    return null;
  }

  function buildZ3Svg() {
    var derived = Z.pool.filter(function(c){ return c.role === "res"; });
    if (!derived.length) return "";
    var keep = {};
    if (Z.emptyId) {
      var st = [Z.emptyId];
      while (st.length) {
        var id = st.pop();
        if (keep[id]) continue;
        keep[id] = true;
        var n = findZ3(id);
        if (n && n.p1) st.push(n.p1);
        if (n && n.p2) st.push(n.p2);
      }
    } else {
      derived.forEach(function(d){ keep[d.id] = true; if (d.p1) keep[d.p1] = true; if (d.p2) keep[d.p2] = true; });
    }
    var nodes = Z.pool.filter(function(c){ return keep[c.id]; });
    var depth = {};
    nodes.forEach(function(n){ depth[n.id] = 0; });
    for (var pass = 0; pass < nodes.length; pass++) {
      nodes.forEach(function(n){
        if (n.p1 && n.p2 && keep[n.p1] && keep[n.p2]) depth[n.id] = Math.max(depth[n.p1], depth[n.p2]) + 1;
      });
    }
    var layers = {}, maxL = 0;
    nodes.forEach(function(n){
      var d = depth[n.id]; if (d > maxL) maxL = d;
      if (!layers[d]) layers[d] = []; layers[d].push(n);
    });
    var W = 900, rowH = 68, padY = 30, H = padY * 2 + (maxL + 1) * rowH - 16;
    var pos = {};
    for (var d = 0; d <= maxL; d++) {
      var arr = layers[d] || [], stepX = W / (arr.length + 1);
      arr.forEach(function(n, idx){ pos[n.id] = { x: stepX * (idx + 1), y: padY + d * rowH, node: n }; });
    }
    var edges = "", boxes = "";
    nodes.forEach(function(n){
      if (!n.p1 || !n.p2 || !pos[n.p1] || !pos[n.p2]) return;
      var p1 = pos[n.p1], p2 = pos[n.p2], cur = pos[n.id];
      var col = n.lits.length === 0 ? "#2f9e44" : "#1971c2";
      edges += "<line x1='" + p1.x + "' y1='" + (p1.y + 17) + "' x2='" + cur.x + "' y2='" + (cur.y - 17) + "' stroke='" + col + "' stroke-width='1.7'/>";
      edges += "<line x1='" + p2.x + "' y1='" + (p2.y + 17) + "' x2='" + cur.x + "' y2='" + (cur.y - 17) + "' stroke='" + col + "' stroke-width='1.7'/>";
      if (n.mguText && n.mguText !== "∅") {
        var mx = (p1.x + p2.x + cur.x * 2) / 4, my = (Math.max(p1.y, p2.y) + cur.y) / 2;
        var tw = Math.max(46, n.mguText.length * 6.2 + 10);
        edges += "<rect x='" + (mx - tw/2) + "' y='" + (my - 9) + "' width='" + tw + "' height='18' rx='5' fill='#e7f5ff' stroke='#74c0fc'/>";
        edges += "<text x='" + mx + "' y='" + (my + 3.5) + "' text-anchor='middle' font-size='10.2' font-weight='700' fill='#1864ab'>" + escHtml(n.mguText) + "</text>";
      }
    });
    nodes.forEach(function(n){
      var p = pos[n.id], isEmpty = n.lits.length === 0;
      var fill = isEmpty ? "#ebfbee" : (n.role === "nt" ? "#fff4e6" : (n.role === "res" ? "#e7f5ff" : "#f8f9fa"));
      var stroke = isEmpty ? "#2f9e44" : (n.role === "nt" ? "#e8590c" : (n.role === "res" ? "#1971c2" : "#868e96"));
      var lbl = isEmpty ? "□  (SPRZECZNOŚĆ · QED ✔)" : n.text;
      if (lbl.length > 38) lbl = lbl.slice(0, 36) + "…";
      var bw = Math.min(270, Math.max(100, lbl.length * 6.3 + 22));
      boxes += "<rect x='" + (p.x - bw/2) + "' y='" + (p.y - 17) + "' width='" + bw + "' height='34' rx='7' fill='" + fill + "' stroke='" + stroke + "' stroke-width='" + (isEmpty ? 2.3 : 1.5) + "'/>";
      boxes += "<text x='" + p.x + "' y='" + (p.y - 3) + "' text-anchor='middle' font-size='9.8' font-weight='700' fill='" + stroke + "'>" + escHtml(n.id + (n.role === "res" ? " (" + n.src + ")" : "")) + "</text>";
      boxes += "<text x='" + p.x + "' y='" + (p.y + 11) + "' text-anchor='middle' font-size='10.8' font-weight='700' fill='#212529'>" + escHtml(lbl) + "</text>";
    });
    return "<div class='z3-tree'><div style='font-size:12px;font-weight:700;color:#495057;margin-bottom:4px'>" +
      (Z.emptyId ? "🌳 Twoje drzewo dowodu rezolucyjnego (do □):" : "🌱 Twoje dotychczasowe kroki:") +
      "</div><svg viewBox='0 0 " + W + " " + H + "' style='width:100%;height:auto;max-height:350px;display:block;background:#fff;border:1px solid #dee2e6;border-radius:6px'>" +
      edges + boxes + "</svg></div>";
  }

  function newZ3Set(seed) {
    Z.seed = Math.max(0, Math.floor(seed)) || 0;
    $(".z3-seed").value = Z.seed;
    var useBase = ($(".z3-preset").value === "base");
    Z.prob = generateZ3Problem(Z.seed, Z.mode, useBase);
    Z.activePath = "eruption";
    Z.ans = { q1a: null, q1b: null, q2a: null, q2b: null, ways: null };
    Z.solvedPaths = {};
    Z.checked = false;
    Z.reveal = false;
    Z.results = null;
    initZ3Pool();
    $(".z3-show").textContent = "👁 Pokaż rozwiązanie";
    $(".z3-note").textContent = "";
    renderZ3();
  }

  function renderZ3Opts(qKey, qObj, dis) {
    var cur = Z.ans[qKey];
    return "<div class='z3-olist'>" + qObj.opts.map(function(o, idx){
      return "<button type='button' class='z3-opt" + (cur === idx ? " z3-opt-on" : "") + "' data-q='" + qKey + "' data-idx='" + idx + "'" + (dis ? " disabled" : "") + ">" +
        "<span class='z3-dot'></span><code>" + escHtml(o.t) + "</code></button>";
    }).join("") + "</div>";
  }

  function renderZ3() {
    var P = Z.prob, dis = locked();
    root.querySelectorAll(".z3-mode button").forEach(function(b){
      b.classList.toggle("z3-on", b.getAttribute("data-mode") === Z.mode);
    });
    $(".z3-preset-wrap").style.display = exam() ? "none" : "flex";
    $(".z3-show").style.display = exam() ? "none" : "";

    $(".z3-rule").innerHTML = exam()
      ? "📏 <b>Tryb Egzamin (3 przystępne kroki = 3 buźki 😀😀😀):</b> Na podstawie numeru zestawu program losuje wariant <b>Zadania 3</b> (bohater, miasto, daty i limit wieku). Rozwiązujesz 3 czytelne kroki: (1) FOPL + luka w wiedzy, (2) CNF + Negacja Tezy, (3) 4-krokowy dowód rezolucyjny na wybranej przez Ciebie ścieżce (tylko 5 klauzul!). 🔒 Odpowiedzi <b>zatwierdzasz raz</b>."
      : "🔓 <b>Tryb Plac zabaw:</b> Możesz przełączyć między <b>📌 Wersją bazową (Markus / Pompeje / 2026 z lab4.pdf)</b> a <b>🎲 Wariantami losowymi</b>, sprawdzać odpowiedzi wielokrotnie, korzystać z <b>💡 Podpowiedzi kroku</b> i przetestować <b>obie ścieżki dowodu</b>!";

    $(".z3-info").innerHTML =
      "<b>Zadanie 3: Czy " + escHtml(P.hero) + " żyje w roku " + P.nowYear + "?</b>" +
      "<span class='z3-badge'>" + escHtml(P.worldName) + "</span>" +
      "<span class='z3-badge' style='background:#1971c2'>Zestaw #" + Z.seed + "</span>" +
      "<div class='z3-story'>" + P.story.map(function(l){ return "<div>" + escHtml(l) + "</div>"; }).join("") + "</div>";

    var r1 = Z.results ? Z.results[0] : null;
    var r2 = Z.results ? Z.results[1] : null;
    var r3 = Z.results ? Z.results[2] : null;
    var sol1 = (Z.reveal && !exam()) || (Z.checked && r1 && !r1.ok);
    var sol2 = (Z.reveal && !exam()) || (Z.checked && r2 && !r2.ok);
    var sol3 = (Z.reveal && !exam()) || (Z.checked && r3 && !r3.ok);

    var po = curPathObj();
    var resCount = Z.pool.filter(function(c){ return c.role === "res"; }).length;
    var anyPathSolved = !!(Z.solvedPaths.eruption || Z.solvedPaths.age);

    var h = "";
    // KROK 1
    h += "<div class='z3-tcard" + (r1 ? (r1.ok ? " z3-tok" : " z3-tbad") : "") + "' style='--c:#1971c2'>" +
      "<div class='z3-thead'><span class='z3-tnum' style='background:#1971c2'>Krok 1 / 3</span><b>Zapis w logice predykatów (FOPL) i brakujący aksjomat</b><span class='z3-tag'>1 pkt 😀</span></div>" +
      "<div class='z3-subbox'>" +
        "<div><b>1A.</b> " + escHtml(P.q1a.prompt) + "</div>" + renderZ3Opts("q1a", P.q1a, dis) +
        "<div style='margin-top:9px;padding-top:7px;border-top:1px dashed #dee2e6'><b>1B.</b> " + escHtml(P.q1b.prompt) + "</div>" + renderZ3Opts("q1b", P.q1b, dis) +
      "</div>" +
      (r1 ? "<div class='z3-tres'><span class='z3-face'>" + (r1.ok ? "😀" : "😢") + "</span><span>" + r1.msg + "</span></div>" : "") +
      (sol1 ? "<div class='z3-sol'><b>Wzorcowo (Krok 1):</b><br>• <b>1A:</b> <code>" + escHtml(P.q1a.opts.filter(function(o){return o.ok;})[0].t) + "</code> — " + escHtml(P.q1a.explain) + "<br>• <b>1B:</b> <code>" + escHtml(P.q1b.opts.filter(function(o){return o.ok;})[0].t) + "</code> — " + escHtml(P.q1b.explain) + "</div>" : "") +
    "</div>";

    // KROK 2
    h += "<div class='z3-tcard" + (r2 ? (r2.ok ? " z3-tok" : " z3-tbad") : "") + "' style='--c:#7048e8'>" +
      "<div class='z3-thead'><span class='z3-tnum' style='background:#7048e8'>Krok 2 / 3</span><b>Zamiana na klauzulę CNF i Zaprzeczenie Tezy (NT)</b><span class='z3-tag'>1 pkt 😀</span></div>" +
      "<div class='z3-subbox'>" +
        "<div><b>2A.</b> " + escHtml(P.q2a.prompt) + "</div>" + renderZ3Opts("q2a", P.q2a, dis) +
        "<div style='margin-top:9px;padding-top:7px;border-top:1px dashed #dee2e6;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px'>" +
          "<div><b>2B.</b> " + escHtml(P.q2b.prompt) + "</div>" +
          "<div class='z3-pills'>" + P.q2b.opts.map(function(o, idx){
            return "<button type='button' class='z3-pill" + (Z.ans.q2b === idx ? " z3-pill-on" : "") + "' data-q='q2b' data-idx='" + idx + "'" + (dis ? " disabled" : "") + "><code>" + escHtml(o.t) + "</code></button>";
          }).join("") + "</div>" +
        "</div>" +
      "</div>" +
      (r2 ? "<div class='z3-tres'><span class='z3-face'>" + (r2.ok ? "😀" : "😢") + "</span><span>" + r2.msg + "</span></div>" : "") +
      (sol2 ? "<div class='z3-sol'><b>Wzorcowo (Krok 2):</b><br>• <b>2A:</b> <code>" + escHtml(P.q2a.opts.filter(function(o){return o.ok;})[0].t) + "</code> — " + escHtml(P.q2a.explain) + "<br>• <b>2B:</b> <code>" + escHtml(P.q2b.opts.filter(function(o){return o.ok;})[0].t) + "</code> — " + escHtml(P.q2b.explain) + "</div>" : "") +
    "</div>";

    // KROK 3
    var pathTabs = "<div class='z3-path-tabs'>" +
      ["eruption", "age"].map(function(pk){
        var pObj = P.paths[pk];
        var on = Z.activePath === pk;
        var doneMark = Z.solvedPaths[pk] ? " ✔" : "";
        return "<button type='button' class='z3-ptab" + (on ? " z3-ptab-on" : "") + "' data-path='" + pk + "'" + (dis ? " disabled" : "") + ">" +
          escHtml(pObj.label) + doneMark + "<div class='z3-psub'>" + escHtml(pObj.shortDesc) + "</div></button>";
      }).join("") +
    "</div>";

    var poolHtml = "<div class='z3-pool'>" + Z.pool.map(function(c){
      var isSel = Z.selected.indexOf(c.id) !== -1;
      var isHint = Z.hintPair && Z.hintPair.indexOf(c.id) !== -1;
      var isEmpty = c.lits.length === 0;
      var cls = "z3-clause z3-role-" + c.role + (isSel ? " z3-csel" : "") + (isHint ? " z3-chint" : "") + (isEmpty ? " z3-cempty" : "");
      return "<button type='button' class='" + cls + "' data-cid='" + escHtml(c.id) + "'" + (dis ? " disabled" : "") + ">" +
        "<span class='z3-cid'>" + escHtml(c.id) + "</span>" +
        "<span class='z3-cbody'><code>" + escHtml(isEmpty ? "□ (SPRZECZNOŚĆ · QED ✔)" : c.text) + "</code>" +
        "<span class='z3-csrc'>" + escHtml(c.src + (c.mguText && c.mguText !== "∅" ? " · MGU " + c.mguText : "")) + "</span></span>" +
      "</button>";
    }).join("") + "</div>";

    var toolbar = "<div class='z3-toolbar'>" +
      "<button type='button' class='z3-undo'" + (dis || resCount === 0 ? " disabled" : "") + ">↩ Cofnij krok</button>" +
      "<button type='button' class='z3-reset'" + (dis || resCount === 0 ? " disabled" : "") + ">🗑 Resetuj ścieżkę</button>" +
      (!exam() ? "<button type='button' class='z3-hint'" + (Z.emptyId ? " disabled" : "") + ">💡 Podpowiedź pary</button>" : "") +
      "<span class='z3-sbadge" + (anyPathSolved ? " z3-sbadge-ok" : "") + "'>" +
        (anyPathSolved ? "✔ Dowód □ gotowy!" : "Kroki na ścieżce: " + resCount + " / 4 · Cel: □") +
      "</span>" +
    "</div>";

    var waysHtml = "<div class='z3-ways'><div><b>3B. Na ile niezależnych sposobów można formalnie wykazać, że " + escHtml(P.hero) + " nie żyje w roku " + P.nowYear + "?</b></div>" +
      "<div class='z3-pills'>" + ["1", "2", "3"].map(function(w){
        return "<button type='button' class='z3-pill" + (Z.ans.ways === w ? " z3-pill-on" : "") + "' data-ways='" + w + "'" + (dis ? " disabled" : "") + ">" + w + "</button>";
      }).join("") + "</div></div>";

    h += "<div class='z3-tcard" + (r3 ? (r3.ok ? " z3-tok" : " z3-tbad") : "") + "' style='--c:#2f9e44'>" +
      "<div class='z3-thead'><span class='z3-tnum' style='background:#2f9e44'>Krok 3 / 3</span><b>4-krokowy dowód rezolucyjny (wybierz 1 z 2 ścieżek!)</b><span class='z3-tag'>1 pkt 😀</span></div>" +
      "<div class='z3-subbox'>" +
        "<div style='margin-bottom:6px'><b>3A. Wybierz ścieżkę dowodu</b> (wystarczy udowodnić <b>jedną</b> z nich — tylko 5 klauzul, 4 kliknięcia par do □!):</div>" +
        pathTabs +
        poolHtml +
        "<div class='z3-log z3-log-" + Z.logType + "'>" + escHtml(Z.logMsg) + "</div>" +
        toolbar +
        buildZ3Svg() +
        waysHtml +
      "</div>" +
      (r3 ? "<div class='z3-tres'><span class='z3-face'>" + (r3.ok ? "😀" : "😢") + "</span><span>" + r3.msg + "</span></div>" : "") +
      (sol3 ? "<div class='z3-sol'><b>Wzorcowa kolejność (wybrana ścieżka):</b> <code>" +
        escHtml(po.refSteps.map(function(st, i){ return (i+1) + ". " + st[0] + " + " + st[1] + " → R" + (i+1); }).join("  →  ")) +
        " (= □)</code><br><b>3B:</b> <b>2</b> — " + escHtml(P.waysExplain) + "</div>" : "") +
    "</div>";

    $(".z3-tasks").innerHTML = h;

    // Bind events
    root.querySelectorAll(".z3-opt, .z3-pill[data-q]").forEach(function(b){
      b.addEventListener("click", function(){
        if (locked()) return;
        Z.ans[b.getAttribute("data-q")] = parseInt(b.getAttribute("data-idx"), 10);
        if (!exam()) Z.results = null;
        renderZ3();
      });
    });
    root.querySelectorAll(".z3-pill[data-ways]").forEach(function(b){
      b.addEventListener("click", function(){
        if (locked()) return;
        Z.ans.ways = b.getAttribute("data-ways");
        if (!exam()) Z.results = null;
        renderZ3();
      });
    });
    root.querySelectorAll(".z3-ptab").forEach(function(b){
      b.addEventListener("click", function(){
        if (locked()) return;
        var pk = b.getAttribute("data-path");
        if (pk !== Z.activePath) {
          Z.activePath = pk;
          initZ3Pool();
          renderZ3();
        }
      });
    });
    root.querySelectorAll(".z3-clause").forEach(function(b){
      b.addEventListener("click", function(){
        if (locked()) return;
        var cid = b.getAttribute("data-cid");
        if (Z.selected.length === 0) {
          Z.selected = [cid];
          var cl = findZ3(cid);
          var firstLit = cl && cl.lits.length ? cl.lits[0] : null;
          var oppHint = firstLit ? ((firstLit.neg ? "" : "¬") + firstLit.pred + "(…)") : "przeciwnego literału";
          Z.logMsg = "Wybrano " + cid + ". Kliknij drugą klauzulę, w której występuje przeciwny literał (np. " + oppHint + ")!";
          Z.logType = "info";
        } else if (Z.selected[0] === cid) {
          Z.selected = [];
          Z.logMsg = "Odznaczono " + cid + ".";
          Z.logType = "info";
        } else {
          var first = Z.selected[0];
          Z.selected = [];
          tryZ3Resolve(first, cid, false);
          if (!exam()) Z.results = null;
        }
        renderZ3();
      });
    });
    var uBtn = $(".z3-undo");
    if (uBtn) uBtn.addEventListener("click", function(){
      if (locked()) return;
      for (var i = Z.pool.length - 1; i >= 0; i--) {
        if (Z.pool[i].role === "res") {
          var rem = Z.pool.pop();
          if (rem.id === Z.emptyId) { Z.emptyId = null; Z.solvedPaths[Z.activePath] = false; }
          Z.selected = [];
          Z.logMsg = "↩ Cofnięto krok " + rem.id + ".";
          Z.logType = "info";
          break;
        }
      }
      renderZ3();
    });
    var rBtn = $(".z3-reset");
    if (rBtn) rBtn.addEventListener("click", function(){
      if (locked()) return;
      Z.solvedPaths[Z.activePath] = false;
      initZ3Pool();
      renderZ3();
    });
    var hBtn = $(".z3-hint");
    if (hBtn) hBtn.addEventListener("click", function(){
      var pair = findZ3Hint();
      if (pair) {
        Z.hintPair = pair;
        Z.logMsg = "💡 Podpowiedź: kliknij podświetlone klauzule " + pair[0] + " oraz " + pair[1] + "!";
        Z.logType = "info";
      }
      renderZ3();
    });

    var cBtn = $(".z3-check");
    if (exam()) {
      cBtn.textContent = Z.checked ? "🔒 Odpowiedzi zatwierdzone" : "🔒 Zatwierdź odpowiedzi";
      cBtn.disabled = Z.checked;
    } else {
      cBtn.textContent = "✔ Sprawdź wszystkie 3 kroki";
      cBtn.disabled = false;
    }

    if (Z.results) {
      var pts = Z.results.filter(function(r){ return r.ok; }).length;
      var faces = Z.results.map(function(r){ return r.ok ? "😀" : "😢"; }).join(" ");
      $(".z3-summary").innerHTML =
        "<b>Wynik: " + pts + " / 3 pkt</b> &nbsp;" + faces +
        (pts === 3 ? " — <b>Gratulacje! Komplet 3 buziek z Zadania 3!</b> (Chcesz większe wyzwanie? Zjedź niżej do ⭐ Zadania dodatkowego!)" : "") +
        (exam() ? "<br><span style='font-size:12.5px;color:#495057'>Kolejna próba = <b>🎲 Nowy zestaw</b>. W trybie <b>🔓 Plac zabaw</b> przetestujesz wersję bazową (Markus / Pompeje / 2026) i obie ścieżki dowodu.</span>" : "");
    } else {
      $(".z3-summary").innerHTML = "";
    }
  }

  function checkZ3() {
    var P = Z.prob, miss = [];
    if (Z.ans.q1a === null || Z.ans.q1b === null) miss.push("Krok 1 (1A i 1B)");
    if (Z.ans.q2a === null || Z.ans.q2b === null) miss.push("Krok 2 (2A i 2B)");
    if (Z.ans.ways === null) miss.push("pytanie 3B (na ile sposobów?)");
    if (miss.length) {
      $(".z3-note").textContent = "Uzupełnij przed sprawdzeniem: " + miss.join(", ") + ".";
      return;
    }
    $(".z3-note").textContent = "";

    var o1a = P.q1a.opts[Z.ans.q1a], o1b = P.q1b.opts[Z.ans.q1b];
    var ok1 = !!(o1a.ok && o1b.ok);
    var msg1 = ok1
      ? "Brawo! Bezbłędna formalizacja FOPL oraz brakujący aksjomat śmiertelności."
      : (!o1a.ok ? "<b>Błąd w 1A:</b> " + escHtml(o1a.why) + " " : "<b>1A ✔</b>. ") +
        (!o1b.ok ? "<b>Błąd w 1B:</b> " + escHtml(o1b.why) : "<b>1B ✔</b>.");

    var o2a = P.q2a.opts[Z.ans.q2a], o2b = P.q2b.opts[Z.ans.q2b];
    var ok2 = !!(o2a.ok && o2b.ok);
    var msg2 = ok2
      ? "Świetnie! Poprawna klauzula CNF oraz trafne zaprzeczenie tezy NT."
      : (!o2a.ok ? "<b>Błąd w 2A:</b> " + escHtml(o2a.why) + " " : "<b>2A ✔</b>. ") +
        (!o2b.ok ? "<b>Błąd w 2B:</b> " + escHtml(o2b.why) : "<b>2B ✔</b>.");

    var proved = !!(Z.solvedPaths.eruption || Z.solvedPaths.age);
    var waysOk = (Z.ans.ways === "2");
    var ok3 = proved && waysOk;
    var usedLabel = (Z.solvedPaths.eruption && Z.solvedPaths.age) ? "obie ścieżki!" : (Z.solvedPaths.eruption ? "Ścieżka 1 (katastrofa)" : "Ścieżka 2 (limit wieku)");
    var msg3 = ok3
      ? "Znakomicie! Wyprowadzono sprzeczność □ (" + usedLabel + ") i poprawnie określono 2 niezależne sposoby dowodu."
      : (!proved ? "<b>Nie wyprowadzono jeszcze klauzuli pustej □</b> w Kroku 3A. " : "<b>Dowód □ ✔</b>. ") +
        (!waysOk ? "<b>Błąd w 3B:</b> wybrano „" + escHtml(Z.ans.ways) + "” (poprawnie: <b>2</b> — katastrofa oraz limit wieku)." : "");

    Z.results = [{ ok: ok1, msg: msg1 }, { ok: ok2, msg: msg2 }, { ok: ok3, msg: msg3 }];
    Z.checked = true;
    renderZ3();
  }

  $(".z3-new").addEventListener("click", function(){ newZ3Set(Math.floor(Math.random() * 90000) + 1000); });
  $(".z3-seed").addEventListener("change", function(){ newZ3Set(parseInt(this.value, 10) || 0); });
  $(".z3-preset").addEventListener("change", function(){ newZ3Set(Z.seed); });
  $(".z3-check").addEventListener("click", checkZ3);
  $(".z3-show").addEventListener("click", function(){
    if (exam()) return;
    Z.reveal = !Z.reveal;
    this.textContent = Z.reveal ? "🙈 Ukryj rozwiązanie" : "👁 Pokaż rozwiązanie";
    if (Z.reveal) {
      initZ3Pool();
      curPathObj().refSteps.forEach(function(st){ tryZ3Resolve(st[0], st[1], true); });
      Z.logMsg = "👁 Pokazano wzorcowy 4-krokowy dowód do □ na wybranej ścieżce.";
      Z.logType = "ok";
    }
    renderZ3();
  });
  root.querySelectorAll(".z3-mode button").forEach(function(b){
    b.addEventListener("click", function(){
      var m = b.getAttribute("data-mode");
      if (Z.mode !== m) { Z.mode = m; newZ3Set(Z.seed); }
    });
  });

  newZ3Set(CFG.seed);
"""


_Z3_CSS = r"""
<style>
.z3-card{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#212529;background:#ffffff;
  border:2px solid #74c0fc;border-radius:10px;padding:14px 16px;max-width:1080px;font-size:13.5px;line-height:1.45}
.z3-card *{box-sizing:border-box}
.z3-card h4{margin:0;font-size:17px;color:#212529}
.z3-top{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;justify-content:space-between;margin-bottom:8px}
.z3-mode{display:inline-flex;border:1px solid #adb5bd;border-radius:8px;overflow:hidden}
.z3-card .z3-mode button{border:none;border-radius:0;background:#f8f9fa;color:#212529;padding:5px 12px;font-size:13.3px}
.z3-card .z3-mode button + button{border-left:1px solid #adb5bd}
.z3-card .z3-mode button.z3-on{background:#1864ab;color:#fff;font-weight:700}
.z3-controls{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin-bottom:6px}
.z3-preset-wrap{display:flex;align-items:center}
.z3-controls label{display:flex;gap:6px;align-items:center;font-weight:600;color:#212529}
.z3-card select,.z3-card input,.z3-card button{font-size:13.2px;padding:4px 10px;border:1px solid #adb5bd;border-radius:6px;
  background:#f8f9fa;color:#212529;cursor:pointer}
.z3-card select,.z3-card input{background:#fff}
.z3-card input.z3-seed{width:95px}
.z3-card button:hover:not(:disabled){background:#e9ecef}
.z3-card button:disabled{opacity:0.5;cursor:default}
.z3-rule{background:#e7f5ff;border-radius:6px;padding:7px 11px;margin:6px 0;color:#1864ab;font-size:13px}
.z3-info{background:#f8f9fa;border:1px solid #dee2e6;border-radius:7px;padding:9px 12px;margin:8px 0;font-size:13px}
.z3-badge{display:inline-block;background:#343a40;color:#fff;font-weight:700;font-size:11.6px;padding:1px 8px;border-radius:10px;margin-left:6px}
.z3-story{margin-top:6px;padding:7px 10px;background:#fff;border:1px solid #dee2e6;border-radius:6px;font-size:12.9px;line-height:1.5}
.z3-tasks{display:flex;flex-direction:column;gap:12px;margin-top:8px}
.z3-tcard{border:2px solid #dee2e6;border-left:6px solid var(--c);border-radius:9px;padding:10px 12px;background:#fff}
.z3-tcard.z3-tok{border-color:#2f9e44;background:#ebfbee}
.z3-tcard.z3-tbad{border-color:#e03131;background:#fff5f5}
.z3-thead{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;font-size:14.5px}
.z3-tnum{color:#fff;font-size:12px;font-weight:700;padding:2px 8px;border-radius:6px}
.z3-tag{margin-left:auto;font-size:11.5px;font-weight:700;color:#495057;background:#e9ecef;border-radius:10px;padding:2px 8px}
.z3-subbox{background:#f8f9fa;border:1px solid #e9ecef;border-radius:7px;padding:9px 11px}
.z3-olist{display:flex;flex-direction:column;gap:5px;margin-top:5px}
.z3-card button.z3-opt{display:flex;align-items:center;gap:8px;text-align:left;width:100%;padding:6px 10px;background:#fff;
  border:1.5px solid #ced4da;border-radius:7px;font-size:12.8px;line-height:1.35}
.z3-card button.z3-opt:hover:not(:disabled){background:#f1f3f5;border-color:#868e96}
.z3-card button.z3-opt.z3-opt-on{background:#e7f5ff;border-color:#1971c2;font-weight:600}
.z3-dot{width:13px;height:13px;border-radius:50%;border:2px solid #868e96;flex:none}
.z3-opt-on .z3-dot{border-color:#1971c2;background:#1971c2}
.z3-path-tabs{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:8px;margin-bottom:9px}
.z3-card button.z3-ptab{text-align:left;padding:7px 11px;border-radius:8px;border:2px solid #ced4da;background:#fff;font-weight:700;font-size:13px}
.z3-card button.z3-ptab.z3-ptab-on{border-color:#1971c2;background:#e7f5ff;color:#1864ab}
.z3-psub{font-weight:400;font-size:11.6px;color:#495057;margin-top:2px}
.z3-pool{display:flex;flex-direction:column;gap:6px;margin-bottom:8px}
.z3-card button.z3-clause{display:flex;align-items:center;gap:9px;padding:6px 10px;border-radius:7px;border:1.5px solid #ced4da;
  background:#fff;font-size:12.6px;text-align:left;width:100%}
.z3-card button.z3-clause.z3-role-nt{background:#fff4e6;border-color:#fd7e14}
.z3-card button.z3-clause.z3-role-res{background:#e7f5ff;border-color:#4dabf7}
.z3-card button.z3-clause.z3-cempty{background:#ebfbee;border-color:#2f9e44;border-width:2px;font-weight:700}
.z3-card button.z3-clause.z3-csel{background:#212529;border-color:#212529;color:#fff}
.z3-card button.z3-clause.z3-csel code,.z3-card button.z3-clause.z3-csel .z3-csrc{color:#fff}
.z3-card button.z3-clause.z3-chint{box-shadow:0 0 0 3px #fcc419;border-color:#f08c00}
.z3-cid{font-weight:800;font-size:11.5px;background:#343a40;color:#fff;padding:2px 7px;border-radius:5px;flex:none}
.z3-role-nt .z3-cid{background:#e8590c}
.z3-role-res .z3-cid{background:#1971c2}
.z3-cempty .z3-cid{background:#2f9e44}
.z3-cbody{display:flex;flex-wrap:wrap;gap:4px 10px;align-items:baseline}
.z3-csrc{font-size:11.6px;color:#6c757d}
.z3-log{border-radius:6px;padding:6px 10px;font-size:12.6px;margin-bottom:7px;border:1px solid #dee2e6}
.z3-log-info{background:#f1f3f5;color:#343a40}
.z3-log-ok{background:#ebfbee;border-color:#8ce99a;color:#2b8a3e;font-weight:600}
.z3-log-warn{background:#fff9db;border-color:#ffd43b;color:#9c6500}
.z3-log-err{background:#fff5f5;border-color:#ffa8a8;color:#c92a2a}
.z3-toolbar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:8px}
.z3-sbadge{margin-left:auto;font-size:12px;font-weight:700;padding:3px 10px;border-radius:12px;background:#e9ecef;color:#495057}
.z3-sbadge.z3-sbadge-ok{background:#2f9e44;color:#fff}
.z3-tree{margin-top:6px}
.z3-ways{margin-top:9px;padding-top:8px;border-top:1px dashed #ced4da;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px}
.z3-pills{display:flex;flex-wrap:wrap;gap:6px}
.z3-card button.z3-pill{padding:4px 12px;border-radius:14px;background:#fff;font-weight:600}
.z3-card button.z3-pill.z3-pill-on{background:#212529;border-color:#212529;color:#fff}
.z3-card button.z3-pill.z3-pill-on code{color:#fff}
.z3-tres{margin-top:8px;display:flex;align-items:center;gap:8px;color:#212529;font-size:13px;background:#fff;padding:6px 8px;border-radius:6px;border:1px solid #dee2e6}
.z3-face{font-size:24px;line-height:1;flex:none}
.z3-sol{margin-top:6px;padding:7px 9px;background:#fff9db;border-left:4px solid #f08c00;border-radius:4px;color:#212529;font-size:12.5px}
.z3-actions{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap;align-items:center}
.z3-card button.z3-check{background:#2f9e44;border-color:#2b8a3e;color:#fff;font-weight:700;padding:6px 14px}
.z3-card button.z3-check:hover:not(:disabled){background:#2b8a3e}
.z3-note{color:#e8590c;min-height:18px;font-size:13px;margin-top:6px}
.z3-summary{margin-top:6px;color:#212529;min-height:20px;font-size:13.5px}
</style>
"""


_Z3_HTML = r"""
<div class="z3-card" id="__ROOT__">
  <div class="z3-top">
    <h4>🧠 Ćwiczenie główne (Zadanie 3): Czy bohater żyje? – 3 kroki (= 3 😀)</h4>
    <div class="z3-mode">
      <button type="button" data-mode="exam">📝 Egzamin (3 kroki = 3 😀)</button>
      <button type="button" data-mode="playground">🔓 Plac zabaw (baza + podpowiedzi)</button>
    </div>
  </div>
  <div class="z3-controls">
    <label class="z3-preset-wrap">Wariant: <select class="z3-preset">
      <option value="base">📌 Wersja bazowa (Markus / Pompeje / 2026)</option>
      <option value="random">🎲 Wariant losowy (z numeru zestawu)</option>
    </select></label>
    <label>Numer zestawu (seed): <input class="z3-seed" type="number" min="0" step="1"></label>
    <button type="button" class="z3-new">🎲 Nowy zestaw</button>
  </div>
  <div class="z3-rule"></div>
  <div class="z3-info"></div>
  <div class="z3-tasks"></div>
  <div class="z3-note"></div>
  <div class="z3-actions">
    <button type="button" class="z3-check">🔒 Zatwierdź odpowiedzi</button>
    <button type="button" class="z3-show">👁 Pokaż rozwiązanie</button>
  </div>
  <div class="z3-summary"></div>
</div>
"""


def build_zadanie3_html(seed: int | None = None, mode: str = "exam") -> str:
    """Buduje przystepny widget 3-krokowy (3 buzki 😀😀😀) oparty na oryginalnym Zadaniu 3 z lab4.pdf."""
    if mode not in MODES:
        raise ValueError(f"mode musi byc jednym z {MODES}")
    if seed is None:
        seed = random.randrange(100000)
    root = "z3-" + uuid.uuid4().hex[:10]
    cfg = json.dumps({"seed": int(seed), "mode": mode})
    ui = _Z3_LOGIC_AND_UI_JS.replace("__ROOT__", root).replace("__CFG__", cfg)
    html = _Z3_HTML.replace("__ROOT__", root)
    return (
        _Z3_CSS
        + html
        + "<script>(function(){\n"
        + _RES_LOGIC_JS
        + "\n"
        + ui
        + "\n})();</script>"
    )


def zadanie3_exercise(seed: int | None = None, mode: str = "exam"):
    """Wyswietla przystepne cwiczenie glowne (Zadanie 3: Czy Markus zyje w 2026?) w 3 krokach (= 3 buzki 😀😀😀):
    - Krok 1: FOPL + brakujacy aksjomat smiertelnosci,
    - Krok 2: CNF + zaprzeczenie tezy NT,
    - Krok 3: 4-krokowy dowod rezolucyjny na wybranej sciezce (tylko 5 klauzul!) + 'Na ile sposobow?'."""
    from IPython.display import HTML, display
    display(HTML(build_zadanie3_html(seed=seed, mode=mode)))
