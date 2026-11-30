"""
lab_predicates.py - Rachunek predykatow pierwszego rzedu (FOPL):
interaktywne wizualizacje (mikro-swiat kwantyfikatorow, grafy pokrewienstwa,
kontrprzyklady ekspresywnosci jezyka) oraz cwiczenie obejmujace pierwsze 5 zadan
z listy "Rachunek predykatow":
  Zadanie 1: Formalizacja zdan jezyka naturalnego (stale, predykaty i ich arnosc, kwantyfikatory, schemat)
  Zadanie 2: Odczytywanie schematow kwantyfikatorowych (p, q, r - np. poeta, poemat, autor)
  Zadanie 3: Definiowanie pojec pokrewienstwa za pomoca predykatow rodzic(x, y) i mezczyzna(x)
  Zadanie 4: Granice ekspresywnosci jezyka (dlaczego nie da sie zdefiniowac: ciotka, wujek, tesciowa, ziec, kum, macocha)
  Zadanie 5: Grafy pokrewienstwa r(x, y) oraz definiowanie predykatow w arytmetyce liczb naturalnych (<, <=, =, +, *, 0, 1)

Dwa tryby cwiczenia:
  * "exam" (📝 Egzamin) - losuje 3 z 5 zadan (zasada 3 buziek 😀 / 3 pkt) z losowa inicjalizacja
    parametrow i podpunktow na podstawie ziarna (seed); jednorazowe zatwierdzenie odpowiedzi (🔒).
  * "playground" (🔓 Plac zabaw) - pokazuje wszystkie 5 zadan naraz, pozwala przelaczac miedzy
    przypadkami bazowymi z listy zadan (wraz z pelnym katalogiem rozwiazan wszystkich podpunktow!)
    a wariantami losowymi, oraz sprawdzac odpowiedzi wielokrotnie.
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
for _sub in ("lab02_stany", "lab03_przeszukiwanie", "lab04_hanoi"):
    _p = os.path.normpath(os.path.join(_HERE, "..", _sub))
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from lab_states import _CSS

MODES = ("exam", "playground")


# --------------------------------------------------------------------------
# Wizualizacje w Pythonie (Matplotlib + HTML):
#   1. show_kinship_graphs() - 6 grafow pokrewienstwa r(x, y) z Zadania 5
#   2. show_expressiveness_counterexample() - izomorficzne modele do Zadania 4
# --------------------------------------------------------------------------
def show_kinship_graphs():
    """Rysuje 6 grafow pokrewienstwa r(x, y) z Zadania 5 (krawedz w gore = rodzic)
    wraz z odpowiadajacymi im formulami rachunku predykatow i interpretacja."""
    from IPython.display import HTML, display

    graphs = [
        (
            "(a) Rodzeństwo rodzone",
            [(0.0, 0.0, "x"), (1.0, 0.0, "y"), (0.0, 1.0, "u"), (1.0, 1.0, "v")],
            [(0, 2), (0, 3), (1, 2), (1, 3)],
            "∃u ∃v [u ≠ v ∧ r(x,u) ∧ r(x,v) ∧ r(y,u) ∧ r(y,v)]",
            "x i y mają oboje tych samych rodziców (u oraz v).",
        ),
        (
            "(b) Kuzynostwo (wspólny dziadek/babcia)",
            [(0.0, 0.0, "x"), (2.0, 0.0, "y"), (0.5, 1.0, "u"), (1.5, 1.0, "v"), (1.0, 2.0, "w")],
            [(0, 2), (2, 4), (1, 3), (3, 4)],
            "∃u ∃v ∃w [r(x,u) ∧ r(y,v) ∧ r(u,w) ∧ r(v,w)]",
            "Rodzic x-a (u) i rodzic y-a (v) mają wspólnego rodzica w.",
        ),
        (
            "(c) Współdziadkowie (wspólny wnuk)",
            [(0.0, 2.0, "x"), (2.0, 2.0, "y"), (0.5, 1.0, "u"), (1.5, 1.0, "v"), (1.0, 0.0, "w")],
            [(4, 2), (2, 0), (4, 3), (3, 1)],
            "∃w ∃u ∃v [r(w,u) ∧ r(w,v) ∧ r(u,x) ∧ r(v,y)]",
            "x i y są dziadkami tego samego wnuka w (z dwóch stron rodziny).",
        ),
        (
            "(d) Rodzic przyrodniego rodzeństwa (macocha/ojczym)",
            [(0.0, 0.0, "x"), (0.0, 1.0, "u"), (1.0, 0.0, "z"), (1.0, 1.0, "y")],
            [(0, 1), (2, 1), (2, 3)],
            "∃u ∃z [r(x,u) ∧ r(z,u) ∧ r(z,y)]",
            "x ma przyrodnie rodzeństwo z (wspólny rodzic u), a y jest drugim rodzicem z.",
        ),
        (
            "(e) Rodzeństwo przyrodnie",
            [(0.5, 0.0, "x"), (1.5, 0.0, "y"), (0.0, 1.0, "u"), (1.0, 1.0, "v"), (2.0, 1.0, "w")],
            [(0, 2), (0, 3), (1, 3), (1, 4)],
            "∃u ∃v ∃w [u ≠ w ∧ r(x,u) ∧ r(x,v) ∧ r(y,v) ∧ r(y,w)]",
            "x i y mają jednego wspólnego rodzica (v) oraz różnych drugich rodziców (u i w).",
        ),
        (
            "(f) Ciotka/wujek będący zarazem rodzeństwem przyrodnim",
            [(1.0, 1.0, "x"), (1.0, 0.0, "y"), (0.0, 1.0, "u"), (0.0, 2.0, "v"), (2.0, 2.0, "w")],
            [(2, 3), (1, 2), (0, 3), (0, 4), (1, 4)],
            "∃u ∃v ∃w [r(x,v) ∧ r(x,w) ∧ r(u,v) ∧ r(y,u) ∧ r(y,w)]",
            "x i u mają wspólnego rodzica v; y jest dzieckiem u oraz drugiego rodzica x-a (w)!",
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.2))
    for ax, (title, nodes, edges, formula, desc) in zip(axes.flat, graphs):
        for i1, i2 in edges:
            x1, y1, _ = nodes[i1]
            x2, y2, _ = nodes[i2]
            ax.plot([x1, x2], [y1, y2], color="#343a40", lw=2.2, zorder=2)
            # Mala strzalka w gore przypominajaca kierunek r(dol, gora)
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            dx, dy = (x2 - x1) * 0.16, (y2 - y1) * 0.16
            ax.annotate(
                "",
                xy=(mx + dx, my + dy),
                xytext=(mx - dx, my - dy),
                arrowprops=dict(arrowstyle="->", color="#1971c2", lw=1.6),
                zorder=3,
            )

        for nx, ny, lbl in nodes:
            is_xy = lbl in ("x", "y")
            fc = "#e03131" if lbl == "x" else ("#f08c00" if lbl == "y" else "#495057")
            ax.scatter([nx], [ny], s=190 if is_xy else 110, color=fc, edgecolors="white", linewidth=1.8, zorder=4)
            ax.text(
                nx,
                ny,
                lbl,
                ha="center",
                va="center",
                color="white",
                fontsize=9.5 if is_xy else 8,
                weight="bold",
                zorder=5,
            )

        xs = [n[0] for n in nodes]
        ys = [n[1] for n in nodes]
        ax.set_xlim(min(xs) - 0.55, max(xs) + 0.55)
        ax.set_ylim(min(ys) - 0.55, max(ys) + 0.55)
        ax.set_title(title, fontsize=10.5, weight="bold", color="#212529")
        ax.text(
            (min(xs) + max(xs)) / 2,
            min(ys) - 0.42,
            formula,
            ha="center",
            va="center",
            fontsize=8.2,
            color="#1864ab",
            bbox=dict(boxstyle="round,pad=0.25", fc="#e7f5ff", ec="#74c0fc", lw=0.8),
        )
        ax.axis("off")

    fig.suptitle(
        "Zadanie 5: Grafy pokrewieństwa r(dół, góra) — krawędź w górę oznacza „jest dzieckiem / ma rodzica”",
        fontsize=12.5,
        weight="bold",
        y=0.99,
    )
    fig.tight_layout()
    display(fig)
    plt.close(fig)

    rows = "".join(
        f"<tr><td><b>{t}</b></td><td><code>{f}</code></td><td>{d}</td></tr>"
        for t, _, _, f, d in graphs
    )
    display(
        HTML(
            _CSS
            + "<table class='ls'><tr><th>Wykres</th><th>Formuła w rachunku predykatów</th><th>Kim są dla siebie x i y?</th></tr>"
            + rows
            + "</table>"
        )
    )


def show_expressiveness_counterexample():
    """Pokazuje wizualnie (na dwoch izomorficznych modelach), dlaczego w jezyku zawierajacym
    tylko predykaty rodzic(x, y) oraz mezczyzna(x) NIE DA SIE zdefiniowac pojec opartych na
    malzenstwie (np. macocha, tesciowa, ziec) ani na obrzadku (kum)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 3.8))
    worlds = [
        (
            ax1,
            "Świat M₁: Anna JEST macochą Piotra\n(Jan i Anna wzięli ślub, ale Anna nie jest matką Piotra)",
            True,
        ),
        (
            ax2,
            "Świat M₂: Anna NIE JEST macochą Piotra\n(Anna to zupełnie obca kobieta; te same fakty rodzic/mężczyzna!)",
            False,
        ),
    ]
    for ax, title, married in worlds:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4.2)
        ax.axis("off")
        ax.set_title(title, fontsize=10.5, weight="bold", color="#212529")

        people = [
            (2.4, 2.9, "Jan", "mężczyzna(Jan) = 1", "#1971c2"),
            (2.4, 1.0, "Piotr", "mężczyzna(Piotr) = 1", "#2f9e44"),
            (7.4, 2.9, "Anna", "mężczyzna(Anna) = 0", "#e03131"),
        ]
        for x, y, name, sub, col in people:
            box = FancyBboxPatch(
                (x - 1.35, y - 0.52),
                2.7,
                1.04,
                boxstyle="round,pad=0.05,rounding_size=0.18",
                fc="#ffffff",
                ec=col,
                lw=2.2,
            )
            ax.add_patch(box)
            ax.text(x, y + 0.14, name, ha="center", va="center", fontsize=11, weight="bold", color=col)
            ax.text(x, y - 0.22, sub, ha="center", va="center", fontsize=8.5, color="#495057")

        ax.annotate(
            "",
            xy=(2.4, 1.56),
            xytext=(2.4, 2.34),
            arrowprops=dict(arrowstyle="->", color="#212529", lw=2.2),
        )
        ax.text(3.75, 1.95, "rodzic(Jan, Piotr) = 1", fontsize=9, weight="bold", color="#212529")

        if married:
            ax.plot([3.8, 6.0], [2.9, 2.9], color="#e8590c", lw=2.4, ls="--")
            ax.text(
                4.9,
                3.28,
                "💍 małżeństwo(Jan, Anna)\n(spoza naszego języka!)",
                ha="center",
                va="center",
                fontsize=8.5,
                color="#d9480f",
                weight="bold",
            )
        else:
            ax.text(
                4.9,
                2.9,
                "brak ślubu\n(brak jakiejkolwiek relacji)",
                ha="center",
                va="center",
                fontsize=8.5,
                color="#868e96",
                style="italic",
            )

        ax.text(
            5.0,
            0.22,
            "W języku {rodzic, mężczyzna} oba światy mają IDENTYCZNE fakty → żadna formuła ich nie odróżni!",
            ha="center",
            va="center",
            fontsize=8.8,
            color="#c92a2a",
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#ffc9c9"),
        )

    fig.tight_layout()
    from IPython.display import display
    display(fig)
    plt.close(fig)


# --------------------------------------------------------------------------
# Interaktywny mikro-swiat kwantyfikatorow (HTML + SVG + JS)
# --------------------------------------------------------------------------
_SANDBOX_HTML = r"""
<style>
.qs-card{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#212529;background:#fff;
  border:1px solid #ced4da;border-radius:10px;padding:12px 14px;max-width:1040px;font-size:13.5px;line-height:1.45}
.qs-card *{box-sizing:border-box}
.qs-card h4{margin:0 0 6px 0;font-size:16.5px;color:#212529}
.qs-top{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;margin-bottom:8px}
.qs-presets{display:flex;flex-wrap:wrap;gap:6px}
.qs-card button{font-size:12.5px;padding:4px 10px;border:1px solid #adb5bd;border-radius:6px;background:#f8f9fa;color:#212529;cursor:pointer}
.qs-card button:hover{background:#e9ecef}
.qs-body{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start}
.qs-left{flex:1 1 380px;min-width:290px;border:1px solid #dee2e6;border-radius:8px;padding:8px;background:#f8f9fa}
.qs-right{flex:1.3 1 440px;min-width:300px;display:flex;flex-direction:column;gap:6px}
.qs-person-row{display:flex;align-items:center;justify-content:space-between;gap:6px;background:#fff;border:1px solid #dee2e6;
  border-radius:6px;padding:5px 8px;margin-bottom:5px}
.qs-pbadge{font-weight:700;font-size:13.5px;min-width:58px}
.qs-ptoggles{display:flex;gap:5px;flex-wrap:wrap}
.qs-card button.qs- chip-on{background:#1971c2;border-color:#1864ab;color:#fff;font-weight:600}
.qs-card button.qs-p-on{background:#1971c2;border-color:#1864ab;color:#fff;font-weight:600}
.qs-card button.qs-q-on{background:#2f9e44;border-color:#2b8a3e;color:#fff;font-weight:600}
.qs-matrix{width:100%;border-collapse:collapse;background:#fff;margin-top:6px;font-size:12.5px}
.qs-matrix th,.qs-matrix td{border:1px solid #ced4da;padding:4px;text-align:center}
.qs-matrix th{background:#e9ecef}
.qs-fcard{border:1.5px solid #dee2e6;border-left:5px solid #868e96;border-radius:7px;padding:6px 9px;background:#fff}
.qs-fcard.qs-true{border-color:#2f9e44;background:#ebfbee}
.qs-fcard.qs-false{border-color:#e03131;background:#fff5f5}
.qs-fhead{display:flex;justify-content:space-between;align-items:center;gap:8px;font-weight:700}
.qs-fval{font-size:12px;padding:1px 8px;border-radius:10px;color:#fff}
.qs-true .qs-fval{background:#2f9e44}
.qs-false .qs-fval{background:#e03131}
.qs-fwhy{font-size:12px;color:#495057;margin-top:3px}
</style>
<div class="qs-card" id="__ROOT__">
  <div class="qs-top">
    <h4>🔬 Mikro-świat rachunku predykatów: sprawdź na żywo, kiedy formuła jest PRAWDZIWA</h4>
    <div class="qs-presets">
      <button type="button" data-pre="default">🌟 Domyślny świat</button>
      <button type="button" data-pre="empty_p">👻 Brak filozofów (P = ∅ – próżna prawda!)</button>
      <button type="button" data-pre="idol">👑 Wszyscy ufają Marii (∃y ∀x)</button>
      <button type="button" data-pre="all_trust">🤝 Każdy ufa każdemu (∀x ∀y)</button>
    </div>
  </div>
  <div style="font-size:12.5px;color:#495057;margin-bottom:8px">
    Uniwersum <b>D = {Jan, Piotr, Maria}</b>. Klikaj przyciski przy osobach, aby włączać/wyłączać własności
    <b>Filozof(x)</b> i <b>Logik(x)</b>, oraz komórki tabeli, aby zmieniać relację <b>Ufa(x, y)</b> (<i>x ufa y</i>).
    Obserwuj po prawej, jak zmienia się wartość logiczna formuł!
  </div>
  <div class="qs-body">
    <div class="qs-left">
      <b>1. Własności jednoargumentowe (unarne):</b>
      <div class="qs-people" style="margin-top:5px"></div>
      <b style="display:block;margin-top:8px">2. Relacja dwuargumentowa Ufa(x, y) — kliknij komórkę:</b>
      <div class="qs-rel"></div>
    </div>
    <div class="qs-right"></div>
  </div>
</div>
<script>
(function(){
  var root = document.getElementById("__ROOT__");
  function $(s){ return root.querySelector(s); }
  var D = ["Jan", "Piotr", "Maria"];
  var W = {
    P: { Jan: true, Piotr: false, Maria: true },
    Q: { Jan: true, Piotr: true, Maria: true },
    R: {
      "Jan,Jan": false, "Jan,Piotr": true,  "Jan,Maria": true,
      "Piotr,Jan": false, "Piotr,Piotr": false, "Piotr,Maria": true,
      "Maria,Jan": true, "Maria,Piotr": false, "Maria,Maria": true
    }
  };

  function setPreset(name) {
    if (name === "default") {
      W.P = { Jan: true, Piotr: false, Maria: true };
      W.Q = { Jan: true, Piotr: true, Maria: true };
      W.R = { "Jan,Jan":false,"Jan,Piotr":true,"Jan,Maria":false, "Piotr,Jan":false,"Piotr,Piotr":false,"Piotr,Maria":true, "Maria,Jan":true,"Maria,Piotr":false,"Maria,Maria":false };
    } else if (name === "empty_p") {
      W.P = { Jan: false, Piotr: false, Maria: false };
      W.Q = { Jan: false, Piotr: true, Maria: false };
    } else if (name === "idol") {
      D.forEach(function(x){ D.forEach(function(y){ W.R[x+","+y] = (y === "Maria"); }); });
    } else if (name === "all_trust") {
      D.forEach(function(x){ D.forEach(function(y){ W.R[x+","+y] = true; }); });
    }
    render();
  }

  function evalFormulas() {
    var out = [];
    // 1. ∀x (Filozof(x) ⇒ Logik(x))
    var c1 = D.filter(function(x){ return W.P[x] && !W.Q[x]; });
    var anyP = D.some(function(x){ return W.P[x]; });
    out.push({
      code: "∀x (Filozof(x) ⇒ Logik(x))",
      nl: "„Każdy filozof jest logikiem” (∀x z implikacją ⇒)",
      ok: c1.length === 0,
      why: c1.length === 0
        ? (anyP ? "Prawda: każdy filozof w uniwersum jest też logikiem." : "Prawda próżna (vacuous truth)! Nie ma żadnego filozofa (poprzednik Filozof(x) jest zawsze fałszywy, więc implikacja 0 ⇒ Q daje 1)!")
        : "Fałsz: kontrprzykładem jest " + c1[0] + " (jest filozofem, ale nie jest logikiem: 1 ⇒ 0 daje 0)."
    });

    // 2. Pułapka: ∀x (Filozof(x) ∧ Logik(x))
    var c2 = D.filter(function(x){ return !(W.P[x] && W.Q[x]); });
    out.push({
      code: "⚠️ Pułapka: ∀x (Filozof(x) ∧ Logik(x))",
      nl: "„Każdy obiekt w uniwersum jest jednocześnie filozofem I logikiem” (∀x z koniunkcją ∧)",
      ok: c2.length === 0,
      why: c2.length === 0
        ? "Prawda: absolutnie każda osoba w D jest jednocześnie filozofem i logikiem."
        : "Fałsz: " + c2[0] + " nie spełnia obu własności naraz. Dlatego „Każdy P jest Q” zapisujemy z ⇒, a NIE z ∧!"
    });

    // 3. ∃x (Filozof(x) ∧ Logik(x))
    var w3 = D.filter(function(x){ return W.P[x] && W.Q[x]; });
    out.push({
      code: "∃x (Filozof(x) ∧ Logik(x))",
      nl: "„Niektórzy filozofowie są logikami” (∃x z koniunkcją ∧)",
      ok: w3.length > 0,
      why: w3.length > 0
        ? "Prawda: świadkiem jest np. " + w3[0] + " (jest jednocześnie filozofem i logikiem)."
        : "Fałsz: w uniwersum nie ma ani jednej osoby będącej jednocześnie filozofem i logikiem."
    });

    // 4. Pułapka: ∃x (Filozof(x) ⇒ Logik(x))
    var w4 = D.filter(function(x){ return !W.P[x] || W.Q[x]; });
    var nonP = D.filter(function(x){ return !W.P[x]; });
    out.push({
      code: "⚠️ Pułapka: ∃x (Filozof(x) ⇒ Logik(x))",
      nl: "Pułapka połączenia ∃x z implikacją ⇒!",
      ok: w4.length > 0,
      why: w4.length > 0
        ? (w3.length === 0 && nonP.length > 0
           ? "UWAGA: Formuła jest PRAWDZIWA (świadek: " + nonP[0] + ", bo NIE jest filozofem, więc 0 ⇒ Q daje 1!), mimo że żaden filozof nie jest logikiem! Dlatego z ∃x używamy ∧, a nie ⇒."
           : "Prawda (świadek: " + w4[0] + ").")
        : "Fałsz: wszyscy w D są filozofami i nikt nie jest logikiem."
    });

    // 5. ∀x ∃y Ufa(x, y)
    var noTrust = D.filter(function(x){ return !D.some(function(y){ return W.R[x+","+y]; }); });
    out.push({
      code: "∀x ∃y Ufa(x, y)",
      nl: "„Każdy komuś ufa” (dla każdego x istnieje choć jeden y – niekoniecznie ten sam!)",
      ok: noTrust.length === 0,
      why: noTrust.length === 0
        ? "Prawda: każda osoba ma w swoim wierszu tabeli przynajmniej jedno „TAK”."
        : "Fałsz: kontrprzykładem jest " + noTrust[0] + " (nie ufa nikomu – cały wiersz to „—”)."
    });

    // 6. ∃y ∀x Ufa(x, y)
    var idols = D.filter(function(y){ return D.every(function(x){ return W.R[x+","+y]; }); });
    out.push({
      code: "∃y ∀x Ufa(x, y)",
      nl: "„Istnieje ktoś, komu ufają wszyscy” (jedna wspólna osoba y dla wszystkich x!)",
      ok: idols.length > 0,
      why: idols.length > 0
        ? "Prawda: osobą y, której ufają wszyscy (cała kolumna „TAK”), jest " + idols.join(", ") + "."
        : "Fałsz: żadna kolumna tabeli nie składa się z samych „TAK”. Zauważ, że ∀x ∃y może być prawdziwe, gdy ∃y ∀x jest fałszywe!"
    });

    // 7. Prawo De Morgana: ¬∃x (Filozof(x) ∧ ¬Logik(x))
    out.push({
      code: "¬∃x (Filozof(x) ∧ ¬Logik(x))  ⇔  ∀x (Filozof(x) ⇒ Logik(x))",
      nl: "Prawo De Morgana dla kwantyfikatorów: „Nie istnieje filozof, który nie jest logikiem”",
      ok: c1.length === 0,
      why: c1.length === 0
        ? "Prawda (zawsze ma tę samą wartość logiczną co pierwsza formuła ∀x (Filozof(x) ⇒ Logik(x))!)."
        : "Fałsz (istnieje taki filozof: " + c1[0] + ")."
    });
    return out;
  }

  function render() {
    var pBox = $(".qs-people");
    pBox.innerHTML = "";
    D.forEach(function(x){
      var row = document.createElement("div");
      row.className = "qs-person-row";
      row.innerHTML =
        "<span class='qs-pbadge'>👤 " + x + "</span>" +
        "<div class='qs-ptoggles'>" +
          "<button type='button' class='qs-btn-p" + (W.P[x] ? " qs-p-on" : "") + "'>Filozof(" + x + ") = " + (W.P[x] ? "1" : "0") + "</button>" +
          "<button type='button' class='qs-btn-q" + (W.Q[x] ? " qs-q-on" : "") + "'>Logik(" + x + ") = " + (W.Q[x] ? "1" : "0") + "</button>" +
        "</div>";
      row.querySelector(".qs-btn-p").addEventListener("click", function(){ W.P[x] = !W.P[x]; render(); });
      row.querySelector(".qs-btn-q").addEventListener("click", function(){ W.Q[x] = !W.Q[x]; render(); });
      pBox.appendChild(row);
    });

    var tbl = "<table class='qs-matrix'><tr><th>x \\ y</th>" + D.map(function(y){ return "<th>" + y + "</th>"; }).join("") + "</tr>";
    D.forEach(function(x){
      tbl += "<tr><th>" + x + "</th>";
      D.forEach(function(y){
        var k = x + "," + y, on = W.R[k];
        tbl += "<td><button type='button' class='qs-rcell" + (on ? " qs-p-on" : "") + "' data-k='" + k + "' style='width:100%'>" +
          (on ? "✔ TAK" : "—") + "</button></td>";
      });
      tbl += "</tr>";
    });
    tbl += "</table>";
    var rBox = $(".qs-rel");
    rBox.innerHTML = tbl;
    rBox.querySelectorAll(".qs-rcell").forEach(function(b){
      b.addEventListener("click", function(){
        var k = b.getAttribute("data-k");
        W.R[k] = !W.R[k];
        render();
      });
    });

    var fBox = $(".qs-right");
    fBox.innerHTML = "";
    evalFormulas().forEach(function(f){
      var d = document.createElement("div");
      d.className = "qs-fcard " + (f.ok ? "qs-true" : "qs-false");
      d.innerHTML =
        "<div class='qs-fhead'><code>" + f.code + "</code><span class='qs-fval'>" + (f.ok ? "PRAWDA (1)" : "FAŁSZ (0)") + "</span></div>" +
        "<div style='font-size:12px;color:#212529;margin-top:2px'>" + f.nl + "</div>" +
        "<div class='qs-fwhy'>" + f.why + "</div>";
      fBox.appendChild(d);
    });
  }

  root.querySelectorAll(".qs-presets button").forEach(function(b){
    b.addEventListener("click", function(){ setPreset(b.getAttribute("data-pre")); });
  });
  setPreset("default");
})();
</script>
"""


def quantifier_sandbox():
    """Wyswietla interaktywny mikro-swiat do eksperymentowania z kwantyfikatorami ∀ i ∃."""
    from IPython.display import HTML, display
    root = "qs-" + uuid.uuid4().hex[:10]
    display(HTML(_SANDBOX_HTML.replace("__ROOT__", root)))


# --------------------------------------------------------------------------
# Interaktywne Cwiczenie: Rachunek predykatow – pierwsze 5 zadan (HTML/SVG/JS)
# --------------------------------------------------------------------------
_PRED_LOGIC_JS = r"""
var PL = (function () {
  function rng(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function shuffle(arr, r) {
    var a = arr.slice();
    for (var i = a.length - 1; i > 0; i--) {
      var j = Math.floor(r() * (i + 1)), tmp = a[i];
      a[i] = a[j]; a[j] = tmp;
    }
    return a;
  }

  // =========================================================================
  // BAZA WIEDZY I PELNY KATALOG ROZWIAZAN DO ZADAN 1 - 5 (z lab3.pdf)
  // =========================================================================

  // Pelny katalog Zadania 1 (a)-(w) do trybu Plac zabaw + pula pytan losowych
  var ZAD1_CATALOG = [
    { id: "(a)", text: "Jan, Piotr i Maria są prawnikami.", consts: "Jan, Piotr, Maria (3)", preds: "Prawnik/1", quants: "brak", formula: "Prawnik(Jan) ∧ Prawnik(Piotr) ∧ Prawnik(Maria)", note: "Koniunkcja trzech zdań atomowych z predykatem jednoargumentowym (unarnym)." },
    { id: "(b)", text: "Wrocław leży nad Odrą.", consts: "Wrocław, Odra (2)", preds: "LeżyNad/2", quants: "brak", formula: "LeżyNad(Wrocław, Odra)", note: "Pojedynczy predykat dwuargumentowy (binarny) łączący dwie stałe indywiduowe." },
    { id: "(c)", text: "Jan lubi Piotra, ale mu nie ufa.", consts: "Jan, Piotr (2)", preds: "Lubi/2, Ufa/2", quants: "brak", formula: "Lubi(Jan, Piotr) ∧ ¬Ufa(Jan, Piotr)", note: "Słówko „ale” w logice odpowiada spójnikowi koniunkcji (∧)." },
    { id: "(d)", text: "Jan, Piotr i Maria wzajemnie sobie ufają.", consts: "Jan, Piotr, Maria (3)", preds: "Ufa/2", quants: "brak", formula: "Ufa(Jan,Piotr) ∧ Ufa(Piotr,Jan) ∧ Ufa(Jan,Maria) ∧ Ufa(Maria,Jan) ∧ Ufa(Piotr,Maria) ∧ Ufa(Maria,Piotr)", note: "Każda z 3 osób ufa pozostałym 2 osobom (3 · 2 = 6 par skierowanych)." },
    { id: "(e)", text: "Piotr i Jan mają tego samego ojca, ale różne matki.", consts: "Piotr, Jan (2)", preds: "Ojciec/2, Matka/2", quants: "∃, ¬∃ (lub ∃!)", formula: "∃!x (Ojciec(x, Piotr) ∧ Ojciec(x, Jan)) ∧ ¬∃y (Matka(y, Piotr) ∧ Matka(y, Jan))", note: "Istnieje wspólny ojciec x obu braci i nie istnieje wspólna matka y." },
    { id: "(f)", text: "Jan jest ojcem Piotra, a matką Piotra jest Maria.", consts: "Jan, Piotr, Maria (3)", preds: "Ojciec/2, Matka/2", quants: "brak", formula: "Ojciec(Jan, Piotr) ∧ Matka(Maria, Piotr)", note: "Dwa fakty relacyjne połączone koniunkcją." },
    { id: "(g)", text: "Każdy ssak jest kręgowcem.", consts: "brak (0)", preds: "Ssak/1, Kręgowiec/1", quants: "∀", formula: "∀x (Ssak(x) ⇒ Kręgowiec(x))", note: "Kwantyfikator ogólny ∀x łączymy z implikacją (⇒), a NIE z koniunkcją!" },
    { id: "(h)", text: "Niektóre kręgowce są ssakami.", consts: "brak (0)", preds: "Kręgowiec/1, Ssak/1", quants: "∃", formula: "∃x (Kręgowiec(x) ∧ Ssak(x))", note: "Kwantyfikator szczegółowy ∃x łączymy z koniunkcją (∧), a NIE z implikacją!" },
    { id: "(i)", text: "Każdy komuś ufa.", consts: "brak (0)", preds: "Ufa/2", quants: "∀x ∃y", formula: "∀x ∃y Ufa(x, y)", note: "Dla każdego x dobieramy jego własnego y (kolejność ∀x ∃y)." },
    { id: "(j)", text: "Każdy ufa każdemu.", consts: "brak (0)", preds: "Ufa/2", quants: "∀x ∀y", formula: "∀x ∀y Ufa(x, y)", note: "Dwa kwantyfikatory ogólne – relacja zachodzi dla każdej pary (x, y)." },
    { id: "(k)", text: "Ktoś ufa każdemu.", consts: "brak (0)", preds: "Ufa/2", quants: "∃x ∀y", formula: "∃x ∀y Ufa(x, y)", note: "Istnieje jedna konkretna osoba x, która ufa wszystkim y." },
    { id: "(l)", text: "Jan ufa wszystkim politykom.", consts: "Jan (1)", preds: "Polityk/1, Ufa/2", quants: "∀", formula: "∀x (Polityk(x) ⇒ Ufa(Jan, x))", note: "Warunek bycia politykiem implikuje zaufanie Jana." },
    { id: "(m)", text: "Jan ufa wszystkim, tylko nie politykom.", consts: "Jan (1)", preds: "Polityk/1, Ufa/2", quants: "∀", formula: "∀x (¬Polityk(x) ⇔ Ufa(Jan, x))", note: "Jan ufa x wtedy i tylko wtedy, gdy x nie jest politykiem: (¬Polityk(x) ⇒ Ufa(Jan,x)) ∧ (Polityk(x) ⇒ ¬Ufa(Jan,x))." },
    { id: "(n)", text: "Jan jest jedynym lekarzem, któremu ufa Piotr.", consts: "Jan, Piotr (2)", preds: "Lekarz/1, Ufa/2, =/2", quants: "∀", formula: "Lekarz(Jan) ∧ Ufa(Piotr, Jan) ∧ ∀x ((Lekarz(x) ∧ Ufa(Piotr, x)) ⇒ x = Jan)", note: "Po pierwsze Jan jest lekarzem i Piotr mu ufa, a każdy taki lekarz x musi być równy Janowi." },
    { id: "(o)", text: "Każdy filozof głosi takie twierdzenie, którego jakiś filozof nie uznaje.", consts: "brak (0)", preds: "Filozof/1, Twierdzenie/1, Głosi/2, Uznaje/2", quants: "∀x ∃y ∃z", formula: "∀x (Filozof(x) ⇒ ∃y (Twierdzenie(y) ∧ Głosi(x, y) ∧ ∃z (Filozof(z) ∧ ¬Uznaje(z, y))))", note: "Dla każdego filozofa x istnieje głoszone przez niego twierdzenie y oraz filozof z, który y nie uznaje." },
    { id: "(p)", text: "Niektórzy filozofowie głoszą twierdzenia, których nikt nie uznaje.", consts: "brak (0)", preds: "Filozof/1, Twierdzenie/1, Głosi/2, Uznaje/2", quants: "∃x ∃y ∀z", formula: "∃x (Filozof(x) ∧ ∃y (Twierdzenie(y) ∧ Głosi(x, y) ∧ ∀z ¬Uznaje(z, y)))", note: "Istnieje filozof x i głoszone przez niego twierdzenie y, którego nie uznaje żaden z." },
    { id: "(q)", text: "Istnieją twierdzenia, których nie uznają tylko filozofowie.", consts: "brak (0)", preds: "Twierdzenie/1, Filozof/1, Uznaje/2", quants: "∃x ∀y", formula: "∃x (Twierdzenie(x) ∧ ∀y (¬Uznaje(y, x) ⇒ Filozof(y)))", note: "„Tylko filozofowie nie uznają x” oznacza: jeśli ktoś (y) nie uznaje x, to musi być filozofem." },
    { id: "(r)", text: "Istnieją twierdzenia uznawane tylko przez filozofów.", consts: "brak (0)", preds: "Twierdzenie/1, Filozof/1, Uznaje/2", quants: "∃x ∀y", formula: "∃x (Twierdzenie(x) ∧ ∀y (Uznaje(y, x) ⇒ Filozof(y)))", note: "„Uznawane tylko przez filozofów” oznacza: jeśli y uznaje x, to y jest filozofem." },
    { id: "(s)", text: "Istnieją twierdzenia głoszone tylko przez tych filozofów, którzy nie znają logiki.", consts: "Logika (1)", preds: "Twierdzenie/1, Filozof/1, Głosi/2, Zna/2", quants: "∃x ∀y", formula: "∃x (Twierdzenie(x) ∧ ∀y ((Filozof(y) ∧ Głosi(y, x)) ⇒ ¬Zna(y, Logika)))", note: "Stała indywiduowa „Logika” oraz implikacja dla każdego filozofa głoszącego x." },
    { id: "(t)", text: "Każdy człowiek zna co najmniej jeden język.", consts: "brak (0)", preds: "Człowiek/1, Język/1, Zna/2", quants: "∀x ∃y", formula: "∀x (Człowiek(x) ⇒ ∃y (Język(y) ∧ Zna(x, y)))", note: "Dla każdego człowieka x istnieje język y taki, że x zna y." },
    { id: "(u)", text: "Każdy student zna co najmniej dwa języki.", consts: "brak (0)", preds: "Student/1, Język/1, Zna/2, =/2", quants: "∀x ∃y ∃z", formula: "∀x (Student(x) ⇒ ∃y ∃z (Język(y) ∧ Język(z) ∧ y ≠ z ∧ Zna(x, y) ∧ Zna(x, z)))", note: "„Co najmniej dwa” wymaga warunku różności y ≠ z (inaczej y i z mogłyby oznaczać ten sam język!)." },
    { id: "(v)", text: "Niektórzy studenci znają dokładnie dwa języki.", consts: "brak (0)", preds: "Student/1, Język/1, Zna/2, =/2", quants: "∃x ∃y ∃z ∀u", formula: "∃x (Student(x) ∧ ∃y ∃z (Język(y) ∧ Język(z) ∧ y ≠ z ∧ Zna(x,y) ∧ Zna(x,z) ∧ ∀u ((Język(u) ∧ Zna(x,u)) ⇒ (u = y ∨ u = z))))", note: "„Dokładnie dwa” = zna co najmniej dwa różne (y ≠ z) oraz każdy znany mu język u jest jednym z tych dwóch." },
    { id: "(w)", text: "Dokładnie dwaj studenci znają co najmniej trzy języki.", consts: "brak (0)", preds: "Student/1, Język/1, Zna/2, =/2", quants: "∃x₁ ∃x₂ ∀s ...", formula: "∃x₁ ∃x₂ (x₁ ≠ x₂ ∧ ZnaMin3(x₁) ∧ ZnaMin3(x₂) ∧ ∀s (ZnaMin3(s) ⇒ (s = x₁ ∨ s = x₂)))", note: "Gdzie ZnaMin3(s) ≡ Student(s) ∧ ∃u ∃v ∃w (Język(u) ∧ Język(v) ∧ Język(w) ∧ u≠v ∧ v≠w ∧ u≠w ∧ Zna(s,u) ∧ Zna(s,v) ∧ Zna(s,w))." }
  ];

  // Pula interaktywnych wariantow do Zadania 1 (pierwszy element to przypadek bazowy)
  var ZAD1_POOL = [
    {
      ref: "(c) + (l)",
      s1_text: "Jan lubi Piotra, ale mu nie ufa.",
      s1_consts: "2",
      s1_arity: "binarne",
      s1_formula: "Lubi(Jan, Piotr) ∧ ¬Ufa(Jan, Piotr)",
      s1_options: [
        { val: "Lubi(Jan, Piotr) ∧ ¬Ufa(Jan, Piotr)", ok: true },
        { val: "Lubi(Jan, Piotr) ⇒ ¬Ufa(Jan, Piotr)", why: "Słówko „ale” w języku naturalnym oznacza współwystępowanie obu faktów (koniunkcję ∧), a nie implikację (⇒)!" },
        { val: "Lubi(Jan, Piotr) ∨ ¬Ufa(Jan, Piotr)", why: "Alternatywa (∨) oznaczałaby „Jan lubi Piotra LUB mu nie ufa”, a zdanie stwierdza oba te fakty jednocześnie (∧)." },
        { val: "∀x (Lubi(Jan, x) ∧ ¬Ufa(Jan, x))", why: "Zdanie mówi o konkretnej stałej indywiduowej (Piotr), a nie o wszystkich obiektach ∀x." }
      ],
      s2_text: "Jan ufa wszystkim politykom.",
      s2_quants: "∀",
      s2_formula: "∀x (Polityk(x) ⇒ Ufa(Jan, x))",
      s2_options: [
        { val: "∀x (Polityk(x) ⇒ Ufa(Jan, x))", ok: true },
        { val: "∀x (Polityk(x) ∧ Ufa(Jan, x))", why: "Pułapka! Zapis ∀x (Polityk(x) ∧ Ufa(Jan, x)) oznacza, że KAŻDY obiekt we Wszechświecie jest politykiem i Jan mu ufa! Kwantyfikator ∀ ograniczamy implikacją (⇒)." },
        { val: "∃x (Polityk(x) ∧ Ufa(Jan, x))", why: "To oznaczałoby tylko, że Jan ufa NIEKTÓRYM politykom (przynajmniej jednemu), a nie WSZYSTKIM." },
        { val: "∀x (Ufa(Jan, x) ⇒ Polityk(x))", why: "Kierunek implikacji odwrócony! To zdanie znaczy „Jan ufa TYLKO politykom”, a nie „Jan ufa WSZYSTKIM politykom”." }
      ]
    },
    {
      ref: "(g) + (h)",
      s1_text: "Każdy ssak jest kręgowcem.",
      s1_consts: "0",
      s1_arity: "unarne",
      s1_formula: "∀x (Ssak(x) ⇒ Kręgowiec(x))",
      s1_options: [
        { val: "∀x (Ssak(x) ⇒ Kręgowiec(x))", ok: true },
        { val: "∀x (Ssak(x) ∧ Kręgowiec(x))", why: "Pułapka! Zapis ∀x (Ssak(x) ∧ Kręgowiec(x)) twierdzi, że absolutnie każdy obiekt w uniwersum jest ssakiem i kręgowcem. Przy ∀x używamy implikacji (⇒)!" },
        { val: "∃x (Ssak(x) ⇒ Kręgowiec(x))", why: "Zdanie dotyczy KAŻDEGO ssaka (∀x), a nie pojedynczego obiektu (∃x)." },
        { val: "∀x (Kręgowiec(x) ⇒ Ssak(x))", why: "Odwrócono kierunek implikacji! To znaczyłoby „Każdy kręgowiec jest ssakiem”." }
      ],
      s2_text: "Niektóre kręgowce są ssakami.",
      s2_quants: "∃",
      s2_formula: "∃x (Kręgowiec(x) ∧ Ssak(x))",
      s2_options: [
        { val: "∃x (Kręgowiec(x) ∧ Ssak(x))", ok: true },
        { val: "∃x (Kręgowiec(x) ⇒ Ssak(x))", why: "Klasyczna pułapka! Zapis ∃x (Kręgowiec(x) ⇒ Ssak(x)) byłby prawdziwy nawet wtedy, gdyby nie istniał żaden ssak – wystarczyłby jeden obiekt niebędący kręgowcem (0 ⇒ 0 daje 1!). Przy ∃x używamy koniunkcji (∧)!" },
        { val: "∀x (Kręgowiec(x) ∧ Ssak(x))", why: "Słowo „niektóre” wyraża kwantyfikator szczegółowy (∃x „istnieje”), a nie ogólny (∀x)." },
        { val: "∀x (Kręgowiec(x) ⇒ Ssak(x))", why: "To oznaczałoby „Wszystkie kręgowce są ssakami”, a nie „Niektóre kręgowce są ssakami”." }
      ]
    },
    {
      ref: "(i) + (k)",
      s1_text: "Wrocław leży nad Odrą, a Kraków leży nad Wisłą.",
      s1_consts: "4",
      s1_arity: "binarne",
      s1_formula: "LeżyNad(Wrocław, Odra) ∧ LeżyNad(Kraków, Wisła)",
      s1_options: [
        { val: "LeżyNad(Wrocław, Odra) ∧ LeżyNad(Kraków, Wisła)", ok: true },
        { val: "LeżyNad(Wrocław, Odra) ⇒ LeżyNad(Kraków, Wisła)", why: "Spójnik „a” łączy dwa niezależnie prawdziwe fakty geograficzne – to koniunkcja (∧), a nie implikacja (⇒)." },
        { val: "Wrocław(Odra) ∧ Kraków(Wisła)", why: "Wrocław, Odra, Kraków i Wisła to stałe indywiduowe (argumenty), a relacją dwuargumentową jest predykat LeżyNad(x, y)." },
        { val: "∃x ∃y (LeżyNad(x, Odra) ∧ LeżyNad(y, Wisła))", why: "W zdaniu występują konkretne nazwy własne (stałe indywiduowe Wrocław i Kraków), a nie nieokreślone zmienne związane kwantyfikatorem." }
      ],
      s2_text: "Każdy student zna co najmniej dwa różne języki.",
      s2_quants: "∀∃",
      s2_formula: "∀x (Student(x) ⇒ ∃y ∃z (Język(y) ∧ Język(z) ∧ y ≠ z ∧ Zna(x, y) ∧ Zna(x, z)))",
      s2_options: [
        { val: "∀x (Student(x) ⇒ ∃y ∃z (Język(y) ∧ Język(z) ∧ y ≠ z ∧ Zna(x, y) ∧ Zna(x, z)))", ok: true },
        { val: "∀x (Student(x) ⇒ ∃y ∃z (Język(y) ∧ Język(z) ∧ Zna(x, y) ∧ Zna(x, z)))", why: "Brakuje warunku y ≠ z! Bez warunku różności zmienne y oraz z mogłyby wskazywać na ten sam jeden język (np. y = Angielski i z = Angielski)!" },
        { val: "∃y ∃z (Język(y) ∧ Język(z) ∧ y ≠ z ∧ ∀x (Student(x) ⇒ (Zna(x, y) ∧ Zna(x, z))))", why: "Zła kolejność kwantyfikatorów (∃y ∃z przed ∀x)! Ten zapis oznacza, że istnieją dwa konkretne języki znane przez wszystkich studentów, a każdy student może przecież znać inną parę języków." },
        { val: "∀x (Student(x) ∧ ∃y ∃z (Język(y) ∧ Język(z) ∧ y ≠ z ∧ Zna(x, y) ∧ Zna(x, z)))", why: "Po kwantyfikatorze ∀x warunek Student(x) musi być połączony implikacją (⇒), a nie koniunkcją (∧)." }
      ]
    },
    {
      ref: "(m) + (r)",
      s1_text: "Anna lubi Piotra, ale Piotr nie lubi Anny.",
      s1_consts: "2",
      s1_arity: "binarne",
      s1_formula: "Lubi(Anna, Piotr) ∧ ¬Lubi(Piotr, Anna)",
      s1_options: [
        { val: "Lubi(Anna, Piotr) ∧ ¬Lubi(Piotr, Anna)", ok: true },
        { val: "Lubi(Anna, Piotr) ∧ ¬Lubi(Anna, Piotr)", why: "To sprzeczność! W drugiej części zdania to Piotr nie lubi Anny, więc kolejność argumentów jest odwrotna: ¬Lubi(Piotr, Anna)." },
        { val: "Lubi(Anna, Piotr) ⇒ ¬Lubi(Piotr, Anna)", why: "Słówko „ale” wyraża koniunkcję (∧), a nie wynikanie (⇒)." },
        { val: "∀x (Lubi(Anna, x) ∧ ¬Lubi(x, Anna))", why: "Zdanie mówi wyłącznie o dwóch stałych indywiduowych (Anna, Piotr), bez kwantyfikatora ogólnego." }
      ],
      s2_text: "Istnieją twierdzenia uznawane tylko przez filozofów.",
      s2_quants: "∃∀",
      s2_formula: "∃x (Twierdzenie(x) ∧ ∀y (Uznaje(y, x) ⇒ Filozof(y)))",
      s2_options: [
        { val: "∃x (Twierdzenie(x) ∧ ∀y (Uznaje(y, x) ⇒ Filozof(y)))", ok: true },
        { val: "∃x (Twierdzenie(x) ∧ ∀y (Filozof(y) ⇒ Uznaje(y, x)))", why: "Pułapka ze słowem „tylko”! Zapis Filozof(y) ⇒ Uznaje(y, x) znaczy „każdy filozof uznaje x”, natomiast „uznawane TYLKO przez filozofów” znaczy: jeśli ktoś uznaje x, to musi być filozofem (Uznaje(y, x) ⇒ Filozof(y))!" },
        { val: "∀x (Twierdzenie(x) ⇒ ∀y (Uznaje(y, x) ⇒ Filozof(y)))", why: "Zdanie mówi „Istnieją twierdzenia” (∃x z koniunkcją ∧), a nie „Wszystkie twierdzenia” (∀x)." },
        { val: "∃x (Twierdzenie(x) ⇒ ∀y (Uznaje(y, x) ⇒ Filozof(y)))", why: "Po kwantyfikatorze egzystencjalnym ∃x głównym spójnikiem musi być koniunkcja (∧), a nie implikacja (⇒)." }
      ]
    }
  ];

  // Pelny katalog Zadania 2 (a)-(f) z lab3.pdf
  var ZAD2_CATALOG = [
    { id: "(a)", schema: "∀x (q(x) ⇒ ∃y (p(y) ∧ r(y, x)))", equiv: "¬∃x (q(x) ∧ ∀y (p(y) ⇒ ¬r(y, x)))", nl: "Każdy poemat ma swojego autora-poetę (każdy poemat został napisany przez jakiegoś poetę).", explain: "Dla każdego x: jeśli x jest poematem (q(x)), to istnieje y będący poetą (p(y)) i autorem x (r(y,x))." },
    { id: "(b)", schema: "∃x (p(x) ∧ ∀y (r(x, y) ⇒ q(y)))", equiv: "∃x (p(x) ∧ ¬∃y (r(x, y) ∧ ¬q(y)))", nl: "Istnieją poeci, którzy są autorami wyłącznie poematów (wszystko, co stworzyli, jest poematem).", explain: "Istnieje poeta x taki, że cokolwiek (y) jest jego autorstwa (r(x,y)), jest poematem (q(y))." },
    { id: "(c)", schema: "∃x ∃y (p(x) ∧ q(y) ∧ ¬r(x, y))", equiv: "¬∀x ∀y ((p(x) ∧ q(y)) ⇒ r(x, y))", nl: "Istnieje poeta i istnieje poemat taki, że ten poeta nie jest autorem tego poematu.", explain: "Wskazujemy parę: poetę x oraz poemat y, między którymi nie zachodzi relacja autorstwa ¬r(x,y)." },
    { id: "(d)", schema: "¬∃x (p(x) ∧ ∀y (q(y) ⇒ r(x, y)))", equiv: "∀x (p(x) ⇒ ∃y (q(y) ∧ ¬r(x, y)))", nl: "Żaden poeta nie jest autorem wszystkich poematów (nie ma poety, który napisałby każdy poemat).", explain: "Negacja istnienia (¬∃x) poety x, który dla każdego poematu y byłby jego autorem." },
    { id: "(e)", schema: "¬∃x (p(x) ∧ ∀y (q(y) ⇒ ¬r(x, y)))", equiv: "∀x (p(x) ⇒ ∃y (q(y) ∧ r(x, y)))", nl: "Nie ma poety, który nie byłby autorem żadnego poematu (czyli: każdy poeta napisał przynajmniej jeden poemat!).", explain: "Przez prawo De Morgana ¬∃x (p(x) ∧ ∀y (q(y) ⇒ ¬r(x,y))) przechodzi w ∀x (p(x) ⇒ ∃y (q(y) ∧ r(x,y)))." },
    { id: "(f)", schema: "¬∀x (p(x) ∧ ∀y (r(x, y) ⇒ q(y)))", equiv: "∃x (¬p(x) ∨ ∃y (r(x, y) ∧ ¬q(y)))", nl: "Nieprawda, że każdy obiekt jest poetą tworzącym wyłącznie poematy (w szczególności: nie wszyscy tworzą wyłącznie poematy).", explain: "Negacja zdania uniwersalnego (¬∀x) zgodnie z prawem De Morgana oznacza istnienie kontrprzykładu (∃x ¬...)." }
  ];

  var ZAD2_DOMAINS = [
    {
      name: "p(x): „x jest poetą”, q(y): „y jest poematem”, r(x, y): „x jest autorem y”",
      items: [
        {
          id: "(a) + (d)",
          f1: "∀x (q(x) ⇒ ∃y (p(y) ∧ r(y, x)))",
          f1_correct: "Każdy poemat został stworzony przez jakiegoś poetę (ma autora-poetę).",
          f1_options: [
            { val: "Każdy poemat został stworzony przez jakiegoś poetę (ma autora-poetę).", ok: true },
            { val: "Każdy poeta jest autorem przynajmniej jednego poematu.", why: "Uwaga na role p i q! W formule pod kwantyfikatorem ∀x stoi q(x) („każdy poemat”), a pod ∃y stoi p(y) („istnieje poeta”)." },
            { val: "Istnieje poeta, który jest autorem wszystkich poematów.", why: "Kolejność kwantyfikatorów to ∀x ∃y (dla każdego poematu istnieje jego autor), a nie ∃y ∀x." },
            { val: "Tylko poeci są autorami poematów.", why: "Formuła mówi, że każdy poemat ma jakiegoś autora-poetę (∃y), ale nie wyklucza współautorów niebędących poetami." }
          ],
          f2: "¬∃x (p(x) ∧ ∀y (q(y) ⇒ r(x, y)))",
          f2_correct: "Żaden poeta nie jest autorem wszystkich poematów.",
          f2_demorgan: "∀x (p(x) ⇒ ∃y (q(y) ∧ ¬r(x, y)))",
          f2_options: [
            { val: "Żaden poeta nie jest autorem wszystkich poematów.", ok: true },
            { val: "Nie ma poety, który nie napisałby przynajmniej jednego poematu.", why: "Wewnątrz formuły stoi r(x, y) bez negacji (∀y (q(y) ⇒ r(x, y)) = „jest autorem wszystkich poematów”), więc ¬∃x neguje istnienie autora WSZYSTKICH poematów." },
            { val: "Żaden poemat nie został napisany przez wszystkich poetów.", why: "Zmienna x oznacza poetę (p(x)), a y oznacza poemat (q(y)), nie odwrotnie." },
            { val: "Istnieje poeta, który nie napisał żadnego poematu.", why: "Formuła zaczyna się od ¬∃x („nie istnieje taki poeta, który…”), a nie od ∃x." }
          ],
          f2_dm_options: [
            { val: "∀x (p(x) ⇒ ∃y (q(y) ∧ ¬r(x, y)))", ok: true },
            { val: "∀x (p(x) ∧ ∃y (q(y) ∧ ¬r(x, y)))", why: "Negacja koniunkcji ¬(p(x) ∧ Φ) daje ¬p(x) ∨ ¬Φ, czyli implikację p(x) ⇒ ¬Φ, a nie koniunkcję!" },
            { val: "∃x (p(x) ⇒ ∀y (q(y) ∧ ¬r(x, y)))", why: "Z prawa De Morgana ¬∃x przechodzi w kwantyfikator ogólny ∀x, a wewnętrzne ¬∀y przechodzi w ∃y." },
            { val: "∀x (p(x) ⇒ ∀y (q(y) ⇒ ¬r(x, y)))", why: "Negacja zdania ∀y (q(y) ⇒ r(x, y)) to ∃y (q(y) ∧ ¬r(x, y)) („istnieje choć jeden poemat, którego x nie napisał”)." }
          ]
        },
        {
          id: "(b) + (e)",
          f1: "∃x (p(x) ∧ ∀y (r(x, y) ⇒ q(y)))",
          f1_correct: "Istnieją poeci, którzy tworzą wyłącznie poematy.",
          f1_options: [
            { val: "Istnieją poeci, którzy tworzą wyłącznie poematy.", ok: true },
            { val: "Istnieje poeta, który jest autorem wszystkich poematów.", why: "Zwróć uwagę na kierunek implikacji: r(x, y) ⇒ q(y) oznacza „jeśli x jest autorem dzieła y, to y jest poematem” (czyli x tworzy TYLKO poematy), a nie q(y) ⇒ r(x, y)!" },
            { val: "Każdy poeta tworzy wyłącznie poematy.", why: "Na początku stoi kwantyfikator egzystencjalny ∃x („istnieją poeci”), a nie ogólny ∀x." },
            { val: "Istnieje poemat napisany przez wszystkich poetów.", why: "Zmienna x spełnia p(x) (jest poetą), a nie q(x) (poematem)." }
          ],
          f2: "¬∃x (p(x) ∧ ∀y (q(y) ⇒ ¬r(x, y)))",
          f2_correct: "Nie ma poety, który nie stworzyłby ani jednego poematu (każdy poeta napisał choć jeden poemat).",
          f2_demorgan: "∀x (p(x) ⇒ ∃y (q(y) ∧ r(x, y)))",
          f2_options: [
            { val: "Nie ma poety, który nie stworzyłby ani jednego poematu (każdy poeta napisał choć jeden poemat).", ok: true },
            { val: "Żaden poeta nie jest autorem wszystkich poematów.", why: "Wewnątrz stoi ¬r(x, y): ∀y (q(y) ⇒ ¬r(x, y)) oznacza „nie napisał żadnego poematu”. Negacja ¬∃x przed tym zdaniem mówi, że taki poeta (bez żadnego poematu) NIE istnieje!" },
            { val: "Żaden poeta nie napisał żadnego poematu.", why: "Podwójne przeczenie (¬∃x … ¬r(x, y)) daje twierdzenie pozytywne: każdy poeta napisał przynajmniej jeden poemat!" },
            { val: "Istnieją poeci, którzy nie napisali żadnego poematu.", why: "Przed kwantyfikatorem ∃x stoi znak negacji ¬ (nie istnieje taki poeta)." }
          ],
          f2_dm_options: [
            { val: "∀x (p(x) ⇒ ∃y (q(y) ∧ r(x, y)))", ok: true },
            { val: "∀x (p(x) ⇒ ∀y (q(y) ⇒ r(x, y)))", why: "Negacja ∀y (q(y) ⇒ ¬r(x, y)) zamienia ∀y na ∃y oraz ¬(q(y) ⇒ ¬r(x,y)) na koniunkcję (q(y) ∧ r(x,y))." },
            { val: "∀x (p(x) ∧ ∃y (q(y) ∧ r(x, y)))", why: "Z prawa De Morgana ¬(A ∧ B) ≡ ¬A ∨ ¬B ≡ A ⇒ ¬B, więc po p(x) musi stać implikacja (⇒)." },
            { val: "∃x (p(x) ∧ ∃y (q(y) ∧ r(x, y)))", why: "Negacja ¬∃x na zewnątrz zamienia kwantyfikator egzystencjalny na ogólny ∀x." }
          ]
        }
      ]
    },
    {
      name: "p(x): „x jest reżyserem”, q(y): „y jest filmem”, r(x, y): „x wyreżyserował y”",
      items: [
        {
          id: "wariant (a) + (d)",
          f1: "∀x (q(x) ⇒ ∃y (p(y) ∧ r(y, x)))",
          f1_correct: "Każdy film został wyreżyserowany przez jakiegoś reżysera.",
          f1_options: [
            { val: "Każdy film został wyreżyserowany przez jakiegoś reżysera.", ok: true },
            { val: "Każdy reżyser wyreżyserował przynajmniej jeden film.", why: "Pod kwantyfikatorem ∀x stoi q(x) („każdy film”), a pod ∃y stoi p(y) („istnieje reżyser”)." },
            { val: "Istnieje reżyser, który wyreżyserował wszystkie filmy.", why: "Kolejność kwantyfikatorów to ∀x ∃y, a nie ∃y ∀x." },
            { val: "Żaden film nie ma więcej niż jednego reżysera.", why: "Kwantyfikator ∃y oznacza „co najmniej jeden”, a nie „dokładnie jeden” (∃!y)." }
          ],
          f2: "¬∃x (p(x) ∧ ∀y (q(y) ⇒ r(x, y)))",
          f2_correct: "Żaden reżyser nie wyreżyserował wszystkich filmów.",
          f2_demorgan: "∀x (p(x) ⇒ ∃y (q(y) ∧ ¬r(x, y)))",
          f2_options: [
            { val: "Żaden reżyser nie wyreżyserował wszystkich filmów.", ok: true },
            { val: "Nie ma reżysera, który nie wyreżyserowałby choć jednego filmu.", why: "Wewnątrz stoi ∀y (q(y) ⇒ r(x, y)), czyli „wyreżyserował każdy film”. Znak ¬∃x oznacza, że nie ma takiego reżysera." },
            { val: "Każdy reżyser wyreżyserował wszystkie filmy.", why: "Na początku stoi ¬∃x (nie istnieje taki reżyser)." },
            { val: "Istnieje film, którego nie wyreżyserował żaden reżyser.", why: "Formuła mówi, że każdy reżyser ma jakiś niewyreżyserowany przez siebie film (∀x … ∃y), a nie jeden wspólny film bez reżysera." }
          ],
          f2_dm_options: [
            { val: "∀x (p(x) ⇒ ∃y (q(y) ∧ ¬r(x, y)))", ok: true },
            { val: "∀x (p(x) ∧ ∃y (q(y) ∧ ¬r(x, y)))", why: "Z prawa De Morgana ¬(p(x) ∧ Φ) daje implikację p(x) ⇒ ¬Φ, a nie koniunkcję." },
            { val: "∀x (p(x) ⇒ ∀y (q(y) ⇒ ¬r(x, y)))", why: "Negacja kwantyfikatora ∀y wewnątrz daje kwantyfikator szczegółowy ∃y." },
            { val: "∃x (p(x) ⇒ ∃y (q(y) ∧ ¬r(x, y)))", why: "Negacja ¬∃x na zewnątrz daje kwantyfikator ogólny ∀x." }
          ]
        }
      ]
    }
  ];

  // Pelny katalog Zadania 3 (a)-(r) z lab3.pdf
  var ZAD3_CATALOG = [
    { id: "(a)", word: "kobieta(x)", def: "¬mężczyzna(x)", note: "W uniwersum ludzi osoba niebędąca mężczyzną jest kobietą." },
    { id: "(b)", word: "ojciec(x, y)", def: "rodzic(x, y) ∧ mężczyzna(x)", note: "x jest rodzicem y oraz x jest mężczyzną." },
    { id: "(c)", word: "matka(x, y)", def: "rodzic(x, y) ∧ ¬mężczyzna(x)", note: "x jest rodzicem y oraz x jest kobietą (¬mężczyzna(x))." },
    { id: "(d)", word: "córka(x, y)", def: "rodzic(y, x) ∧ ¬mężczyzna(x)", note: "Uwaga na kolejność argumentów! y jest rodzicem x (rodzic(y, x)) oraz x jest kobietą." },
    { id: "(e)", word: "brat_rodzony(x, y)", def: "mężczyzna(x) ∧ x ≠ y ∧ ∃u ∃v (ojciec(u,x) ∧ ojciec(u,y) ∧ matka(v,x) ∧ matka(v,y))", note: "x jest mężczyzną różnym od y (x ≠ y!) i mają tego samego ojca u oraz tę samą matkę v." },
    { id: "(f)", word: "brat_przyrodni(x, y)", def: "mężczyzna(x) ∧ x ≠ y ∧ ∃z (rodzic(z,x) ∧ rodzic(z,y) ∧ ¬∃u (u ≠ z ∧ rodzic(u,x) ∧ rodzic(u,y)))", note: "Mają dokładnie jednego wspólnego rodzica z (równoważnie: wspólnego ojca ALBO wspólną matkę – spójnik XOR ⊻)." },
    { id: "(g)", word: "kuzyn(x, y)", def: "mężczyzna(x) ∧ ∃u ∃v (rodzic(u,x) ∧ rodzic(v,y) ∧ u ≠ v ∧ ∃w (rodzic(w,u) ∧ rodzic(w,v)))", note: "Syn rodzeństwa rodzica: rodzic x-a (u) i rodzic y-a (v) są rodzeństwem (mają wspólnego rodzica w)." },
    { id: "(h)", word: "dziadek_od_strony_ojca(x, y)", def: "∃u (ojciec(x, u) ∧ ojciec(u, y))", note: "Mężczyzna(x) ∧ ∃u (rodzic(x,u) ∧ mężczyzna(u) ∧ rodzic(u,y)) — ojciec ojca." },
    { id: "(i)", word: "dziadek_od_strony_matki(x, y)", def: "∃u (ojciec(x, u) ∧ matka(u, y))", note: "Mężczyzna(x) ∧ ∃u (rodzic(x,u) ∧ ¬mężczyzna(u) ∧ rodzic(u,y)) — ojciec matki." },
    { id: "(j)", word: "dziadek(x, y)", def: "mężczyzna(x) ∧ ∃u (rodzic(x, u) ∧ rodzic(u, y))", note: "Ojciec dowolnego rodzica u osoby y." },
    { id: "(k)", word: "babka(x, y)", def: "¬mężczyzna(x) ∧ ∃u (rodzic(x, u) ∧ rodzic(u, y))", note: "Matka dowolnego rodzica u osoby y." },
    { id: "(l)", word: "wnuczka(x, y)", def: "¬mężczyzna(x) ∧ ∃u (rodzic(y, u) ∧ rodzic(u, x))", note: "x jest kobietą, a y jest rodzicem rodzica u osoby x (odwrócony kierunek względem babki/dziadka!)." },
    { id: "(m)", word: "przodek_do_2_pokolenia(x, y)", def: "rodzic(x, y) ∨ ∃u (rodzic(x, u) ∧ rodzic(u, y))", note: "Rodzic (1 pokolenie wstecz) LUB dziadek/babka (2 pokolenia wstecz)." },
    { id: "(n)", word: "przodek_do_3_pokolenia(x, y)", def: "rodzic(x, y) ∨ ∃u (rodzic(x, u) ∧ rodzic(u, y)) ∨ ∃u ∃v (rodzic(x, u) ∧ rodzic(u, v) ∧ rodzic(v, y))", note: "Alternatywa łańcuchów długości 1, 2 lub 3." },
    { id: "(o)", word: "przodek_do_n_pokolenia(x, y)", def: "rodzic(x, y) ∨ … ∨ ∃z₁…∃zₙ₋₁ (rodzic(x, z₁) ∧ … ∧ rodzic(zₙ₋₁, y))", note: "Alternatywa łańcuchów predykatu rodzic od 1 aż do n kroków." },
    { id: "(p)", word: "przodek(x, y)", def: "rodzic(x, y) ∨ ∃z (rodzic(x, z) ∧ przodek(z, y))", note: "Domknięcie przechodnie relacji rodzic (definicja rekurencyjna / w Prologu dwie klauzule Horna!)." },
    { id: "(q)", word: "potomek(x, y)", def: "przodek(y, x)", note: "x jest potomkiem y wtedy i tylko wtedy, gdy y jest przodkiem x." },
    { id: "(r)", word: "krewny(x, y)", def: "x = y ∨ przodek(x, y) ∨ przodek(y, x) ∨ ∃z (przodek(z, x) ∧ przodek(z, y))", note: "Osoby połączone więzami krwi – posiadające wspólnego przodka z (lub będące przodkiem jedna drugiej)." }
  ];

  var ZAD3_POOL = [
    {
      id: "(d) córka + (e) brat rodzony",
      t1_word: "córka(x, y)",
      t1_desc: "„x jest córką y” (pamiętaj: rodzic(a, b) oznacza, że a jest rodzicem b!)",
      t1_quant: "none",
      t1_gender: "not_m_x",
      t1_rel: "r_yx",
      t1_display: "¬mężczyzna(x) ∧ rodzic(y, x)",
      t2_word: "brat_rodzony(x, y)",
      t2_desc: "„x jest bratem rodzonym y” (wspólny ojciec i wspólna matka)",
      t2_options: [
        { val: "mężczyzna(x) ∧ x ≠ y ∧ ∃u ∃v (ojciec(u, x) ∧ ojciec(u, y) ∧ matka(v, x) ∧ matka(v, y))", ok: true },
        { val: "mężczyzna(x) ∧ ∃u ∃v (ojciec(u, x) ∧ ojciec(u, y) ∧ matka(v, x) ∧ matka(v, y))", why: "Pułapka! Brakuje warunku x ≠ y – bez niego każdy mężczyzna byłby swoim własnym bratem rodzonym (bo ma tego samego ojca i matkę co on sam)!" },
        { val: "mężczyzna(x) ∧ x ≠ y ∧ ∃u (rodzic(u, x) ∧ rodzic(u, y))", why: "To definicja brata (ogólnie: rodzonego LUB przyrodniego), ponieważ wymaga tylko jednego wspólnego rodzica u, a nie obojga rodziców!" },
        { val: "mężczyzna(y) ∧ x ≠ y ∧ ∃u ∃v (ojciec(u, x) ∧ ojciec(u, y) ∧ matka(v, x) ∧ matka(v, y))", why: "W predykacie brat_rodzony(x, y) to x ma być bratem dla y, więc płci męskiej musi być x (mężczyzna(x)), a niekoniecznie y (y może być siostrą!)." }
      ]
    },
    {
      id: "(i) dziadek od strony matki + (f) brat przyrodni",
      t1_word: "dziadek_od_strony_matki(x, y)",
      t1_desc: "„x jest dziadkiem y od strony matki” (ojciec matki u osoby y)",
      t1_quant: "eu",
      t1_gender: "m_x_not_m_u",
      t1_rel: "r_xu_uy",
      t1_display: "∃u (mężczyzna(x) ∧ ¬mężczyzna(u) ∧ rodzic(x, u) ∧ rodzic(u, y))",
      t2_word: "brat_przyrodni(x, y)",
      t2_desc: "„x jest bratem przyrodnim y” (dokładnie jeden wspólny rodzic)",
      t2_options: [
        { val: "mężczyzna(x) ∧ x ≠ y ∧ ∃z (rodzic(z, x) ∧ rodzic(z, y) ∧ ¬∃u (u ≠ z ∧ rodzic(u, x) ∧ rodzic(u, y)))", ok: true },
        { val: "mężczyzna(x) ∧ x ≠ y ∧ ¬∃z (rodzic(z, x) ∧ rodzic(z, y))", why: "Zapis ¬∃z (rodzic(z, x) ∧ rodzic(z, y)) oznacza, że x i y nie mają ŻADNEGO wspólnego rodzica (są sobie zupełnie obcy)!" },
        { val: "mężczyzna(x) ∧ x ≠ y ∧ ∃z (rodzic(z, x) ∧ rodzic(z, y))", why: "Ten zapis dopuszcza również brata rodzonego (gdy oprócz rodzica z wspólny jest też drugi rodzic u)." },
        { val: "mężczyzna(x) ∧ ∃u ∃v ((ojciec(u, x) ∧ ojciec(u, y)) ∧ (matka(v, x) ∧ matka(v, y)))", why: "Koniunkcja wspólnego ojca i wspólnej matki opisuje brata rodzonego, a dla brata przyrodniego potrzebna jest alternatywa rozłączna (XOR ⊻)." }
      ]
    },
    {
      id: "(l) wnuczka + (m) przodek do 2. pokolenia",
      t1_word: "wnuczka(x, y)",
      t1_desc: "„x jest wnuczką y” (córka dziecka u osoby y)",
      t1_quant: "eu",
      t1_gender: "not_m_x",
      t1_rel: "r_yu_ux",
      t1_display: "∃u (¬mężczyzna(x) ∧ rodzic(y, u) ∧ rodzic(u, x))",
      t2_word: "przodek_do_2_pokolenia(x, y)",
      t2_desc: "„x jest przodkiem y do drugiego pokolenia wstecz” (rodzic lub dziadek/babka)",
      t2_options: [
        { val: "rodzic(x, y) ∨ ∃u (rodzic(x, u) ∧ rodzic(u, y))", ok: true },
        { val: "rodzic(x, y) ∧ ∃u (rodzic(x, u) ∧ rodzic(u, y))", why: "Użyto koniunkcji (∧) zamiast alternatywy (∨)! Koniunkcja wymagałaby, aby x był JEDNOCZEŚNIE rodzicem i dziadkiem y." },
        { val: "rodzic(y, x) ∨ ∃u (rodzic(y, u) ∧ rodzic(u, x))", why: "Odwrócono kierunek relacji! To definicja potomka do 2. pokolenia (dziecko lub wnuk), a nie przodka." },
        { val: "∀u (rodzic(x, u) ⇒ rodzic(u, y))", why: "To zdanie byłoby prawdziwe dla każdej bezdzietnej osoby x (próżna prawda implikacji)!" }
      ]
    }
  ];

  // Pelny katalog Zadania 4 (a)-(f) z lab3.pdf
  var ZAD4_CATALOG = [
    { id: "(a)", word: "ciotka(x, y)", reason: "W języku polskim „ciotka” obejmuje nie tylko siostrę rodzica, ale też żonę wujka (brata rodzica) – czyli relację powinowactwa przez małżeństwo. (Dodatkowo bez predykatu równości „=” nie da się też odróżnić siostry matki od samej matki!).", missing: "małżeństwo(u, v) [oraz =]", def_with_extra: "siostra_rodzica(x, y) ∨ (¬mężczyzna(x) ∧ ∃w (brat_rodzica(w, y) ∧ małżeństwo(x, w)))" },
    { id: "(b)", word: "wujek(x, y)", reason: "Analogicznie do ciotki: „wujek” to także mąż ciotki (siostry rodzica) – relacja wymaga znajomości zawartych małżeństw, których nie ma w {rodzic, mężczyzna}.", missing: "małżeństwo(u, v) [oraz =]", def_with_extra: "brat_rodzica(x, y) ∨ (mężczyzna(x) ∧ ∃c (siostra_rodzica(c, y) ∧ małżeństwo(x, c)))" },
    { id: "(c)", word: "teściowa(x, y)", reason: "Teściowa to matka współmałżonka (żony lub męża). Jeśli małżonkowie nie mają jeszcze wspólnego dziecka, w grafie relacji rodzic(a, b) nie istnieje żadna ścieżka łącząca y z teściową x!", missing: "małżeństwo(u, v)", def_with_extra: "¬mężczyzna(x) ∧ ∃z (małżeństwo(y, z) ∧ rodzic(x, z))" },
    { id: "(d)", word: "zięć(x, y)", reason: "Zięć to mąż córki. Bez predykatu małżeństwo(x, z) nie odróżnimy męża bezdzietnej córki od dowolnego obcego mężczyzny (a nawet przy wspólnym dziecku – biologiczny ojciec dziecka nie musi być mężem córki!).", missing: "małżeństwo(u, v)", def_with_extra: "mężczyzna(x) ∧ ∃z (córka(z, y) ∧ małżeństwo(x, z))" },
    { id: "(e)", word: "kum(x, y)", reason: "Kum to ojciec chrzestny względem rodziców dziecka (lub odwrotnie). Jest to relacja obrzędowa/społeczna wynikająca z chrztu, całkowicie niezależna od biologicznego rodzicielstwa i płci!", missing: "rodzic_chrzestny(u, v)", def_with_extra: "mężczyzna(x) ∧ ∃d ((rodzic_chrzestny(x, d) ∧ rodzic(y, d)) ∨ (rodzic(x, d) ∧ rodzic_chrzestny(y, d)))" },
    { id: "(f)", word: "macocha(x, y)", reason: "Macocha to druga żona ojca (niebędąca biologiczną matką y). Sam fakt posiadania wspólnego dziecka z ojcem y nie czyni kobiety żoną ojca, a żona ojca nie musi mieć z nim własnych dzieci!", missing: "małżeństwo(u, v)", def_with_extra: "¬mężczyzna(x) ∧ ¬rodzic(x, y) ∧ ∃z (ojciec(z, y) ∧ małżeństwo(x, z))" }
  ];

  var ZAD4_POOL = [
    {
      id: "(c) teściowa + (f) macocha",
      word1: "teściowa(x, y)",
      word2: "macocha(x, y)",
      why_options: [
        { val: "Ponieważ język {rodzic, mężczyzna} opisuje tylko biologiczne pochodzenie i płeć, a teściowa i macocha to relacje powinowactwa wynikające z zawarcia małżeństwa (ślubu) – istnieją dwa światy o identycznych faktach rodzic/mężczyzna, w których dana kobieta jest lub nie jest teściową/macochą.", ok: true },
        { val: "Ponieważ w rachunku predykatów pierwszego rzędu nie wolno używać więcej niż dwóch kwantyfikatorów egzystencjalnych naraz.", why: "W rachunku predykatów można używać dowolnie wielu kwantyfikatorów – problemem nie jest składnia logiki, lecz brak predykatu małżeństwo(u, v) w słowniku!" },
        { val: "Ponieważ nie mamy osobnego predykatu kobieta(x), więc nie da się określić płci żeńskiej.", why: "Predykat kobieta(x) da się bez problemu zdefiniować w tym języku jako ¬mężczyzna(x) (Zadanie 3a)!" },
        { val: "Ponieważ teściowa i macocha wymagają definicji rekurencyjnej nieskończonej długości.", why: "Obie relacje dotyczą bezpośredniego pokolenia rodziców/małżonków – nie są rekurencyjne, brakuje w nich po prostu relacji małżeństwa." }
      ],
      def_prompt: "Gdybyśmy rozszerzyli język o predykat małżeństwo(u, v) („u i v są małżeństwem”), jak poprawnie zdefiniujemy predykat macocha(x, y) („x jest macochą y”)?",
      def_options: [
        { val: "¬mężczyzna(x) ∧ ¬rodzic(x, y) ∧ ∃z (rodzic(z, y) ∧ mężczyzna(z) ∧ małżeństwo(x, z))", ok: true },
        { val: "¬mężczyzna(x) ∧ ∃z (rodzic(z, y) ∧ mężczyzna(z) ∧ małżeństwo(x, z))", why: "Pułapka! Brakuje warunku ¬rodzic(x, y) – bez niego biologiczna matka dziecka (będąca żoną ojca z!) również zostałaby uznana za „macochę”!" },
        { val: "¬mężczyzna(x) ∧ ¬rodzic(x, y) ∧ ∃z (rodzic(x, z) ∧ rodzic(y, z))", why: "Ten zapis w ogóle nie używa małżeństwa i mówi, że x i y mają wspólne dziecko z." },
        { val: "¬mężczyzna(x) ∧ ∃z (małżeństwo(y, z) ∧ rodzic(x, z))", why: "To definicja teściowej (matki małżonka z osoby y), a nie macochy (żony ojca z osoby y)!" }
      ]
    },
    {
      id: "(d) zięć + (e) kum",
      word1: "zięć(x, y)",
      word2: "kum(x, y)",
      why_options: [
        { val: "Ponieważ „zięć” wymaga relacji prawno-społecznej małżeństwa (mąż córki), a „kum” relacji obrzędowej chrztu (ojciec chrzestny) – żadna z tych relacji nie wynika z samego biologicznego rodzicielstwa rodzic(x, y) i płci mężczyzna(x).", ok: true },
        { val: "Ponieważ zięć może mieć wspólne dziecko z córką y, co zawsze wystarcza do jednoznacznego zdefiniowania zięcia i kuma.", why: "Nawet posiadanie wspólnego dziecka nie jest równoważne ślubowi (a bezdzietny mąż córki też jest zięciem!), natomiast kum (ojciec chrzestny) nie jest biologicznym rodzicem dziecka." },
        { val: "Ponieważ w języku brakuje kwantyfikatora szczegółowego ∃x.", why: "Kwantyfikator ∃x jest częścią każdego języka rachunku predykatów – brakuje odpowiednich predykatów bazowych (małżeństwo, chrzest)." },
        { val: "Ponieważ słowa te dotyczą mężczyzn, a predykat mężczyzna(x) jest jednoargumentowy.", why: "Jednoargumentowy predykat mężczyzna(x) w zupełności wystarcza do określenia płci męskiej (tak jak w ojciec(x, y) czy brat(x, y))." }
      ],
      def_prompt: "Gdybyśmy dodali do języka predykat małżeństwo(u, v), jak poprawnie zdefiniujemy predykat zięć(x, y) („x jest zięciem y”)?",
      def_options: [
        { val: "mężczyzna(x) ∧ ∃z (rodzic(y, z) ∧ ¬mężczyzna(z) ∧ małżeństwo(x, z))", ok: true },
        { val: "mężczyzna(x) ∧ ∃z (rodzic(z, y) ∧ ¬mężczyzna(z) ∧ małżeństwo(x, z))", why: "Uwaga na kierunek rodzic(y, z)! Zapis rodzic(z, y) oznacza, że z jest matką y (wtedy x byłby mężem matki, czyli ojczymem y!), a z ma być córką y: rodzic(y, z)." },
        { val: "¬mężczyzna(x) ∧ ∃z (rodzic(y, z) ∧ mężczyzna(z) ∧ małżeństwo(x, z))", why: "To definicja synowej (żony syna), a nie zięcia (męża córki)!" },
        { val: "mężczyzna(x) ∧ ∃z (małżeństwo(y, z) ∧ rodzic(z, x))", why: "To oznaczałoby syna małżonka osoby y (pasierba lub syna), a nie męża córki." }
      ]
    }
  ];

  // Pelny katalog Zadania 5: czesc A (grafy pokrewienstwa a-f) oraz czesc B (arytmetyka a-f)
  var ZAD5_GRAPHS = [
    {
      id: "(a)",
      nodes: [{ x: 45, y: 110, lbl: "x" }, { x: 135, y: 110, lbl: "y" }, { x: 45, y: 30, lbl: "u" }, { x: 135, y: 30, lbl: "v" }],
      edges: [[0, 2], [0, 3], [1, 2], [1, 3]],
      formula: "∃u ∃v (u ≠ v ∧ r(x, u) ∧ r(x, v) ∧ r(y, u) ∧ r(y, v))",
      rel: "Rodzeństwo rodzone (mają oboje tych samych rodziców u i v).",
      options: [
        { val: "Rodzeństwo rodzone (mają oboje tych samych rodziców u i v).", ok: true },
        { val: "Rodzeństwo przyrodnie (mają tylko jednego wspólnego rodzica).", why: "Na rysunku (a) zarówno z x, jak i z y wychodzą krawędzie w górę do OBU wierzchołków u oraz v (dwoje wspólnych rodziców)." },
        { val: "Kuzynostwo (mają wspólnego dziadka lub babcię).", why: "Krawędzie mają długość 1 (bezpośredni rodzice), a nie długość 2 (dziadkowie jak na rysunku b)." },
        { val: "Małżonkowie mający dwoje wspólnych dzieci.", why: "Pamiętaj o konwencji z zadania: wierzchołek na GÓRZE jest rodzicem wierzchołka na DOLE! Ponieważ x i y są na dole, to górne wierzchołki są ich rodzicami, a nie dziećmi." }
      ]
    },
    {
      id: "(b)",
      nodes: [{ x: 25, y: 115, lbl: "x" }, { x: 155, y: 115, lbl: "y" }, { x: 58, y: 70, lbl: "u" }, { x: 122, y: 70, lbl: "v" }, { x: 90, y: 22, lbl: "w" }],
      edges: [[0, 2], [2, 4], [1, 3], [3, 4]],
      formula: "∃u ∃v ∃w (r(x, u) ∧ r(y, v) ∧ r(u, w) ∧ r(v, w))",
      rel: "Kuzynostwo (ich rodzice u i v mają wspólnego rodzica w, czyli x i y mają wspólnego dziadka/babcię).",
      options: [
        { val: "Kuzynostwo (ich rodzice u i v mają wspólnego rodzica w, czyli x i y mają wspólnego dziadka/babcię).", ok: true },
        { val: "Współdziadkowie mający wspólnego wnuka.", why: "Spójrz na położenie x i y: na rysunku (b) x i y znajdują się na samym DOLE (są wnukami wierzchołka w na górze!). Współdziadkowie to rysunek (c)." },
        { val: "Rodzeństwo rodzone.", why: "x i y mają różnych rodziców (u oraz v), a wspólny wierzchołek w znajduje się dopiero dwa poziomy wyżej (pokolenie dziadków)." },
        { val: "Pradziadek i prawnuk.", why: "x i y są na tym samym poziomie pokoleniowym (na dole), obaj o 2 kroki w dół od wspólnego przodka w." }
      ]
    },
    {
      id: "(c)",
      nodes: [{ x: 25, y: 22, lbl: "x" }, { x: 155, y: 22, lbl: "y" }, { x: 58, y: 70, lbl: "u" }, { x: 122, y: 70, lbl: "v" }, { x: 90, y: 115, lbl: "w" }],
      edges: [[4, 2], [2, 0], [4, 3], [3, 1]],
      formula: "∃w ∃u ∃v (r(w, u) ∧ r(w, v) ∧ r(u, x) ∧ r(v, y))",
      rel: "Współdziadkowie (dziadkowie tego samego wnuka w z dwóch stron rodziny).",
      options: [
        { val: "Współdziadkowie (dziadkowie tego samego wnuka w z dwóch stron rodziny).", ok: true },
        { val: "Kuzynostwo (wspólny dziadek lub babcia).", why: "Na rysunku (c) x i y są na samej GÓRZE, a wspólny wierzchołek w jest na samym DOLE! Ponieważ góra = rodzic, w jest dzieckiem u i v, czyli wnukiem x oraz y." },
        { val: "Rodzeństwo przyrodnie.", why: "x i y nie mają na wykresie żadnych rodziców powyżej siebie – są przodkami (dziadkami) dla dolnego wierzchołka w." },
        { val: "Rodzice tego samego dziecka.", why: "Między x i y a dolnym wierzchołkiem w jest jeszcze pośrednie pokolenie rodziców (u oraz v) – odległość wynosi 2 pokolenia." }
      ]
    },
    {
      id: "(d)",
      nodes: [{ x: 45, y: 110, lbl: "x" }, { x: 45, y: 30, lbl: "u" }, { x: 135, y: 110, lbl: "z" }, { x: 135, y: 30, lbl: "y" }],
      edges: [[0, 1], [2, 1], [2, 3]],
      formula: "∃u ∃z (r(x, u) ∧ r(z, u) ∧ r(z, y))",
      rel: "y jest drugim rodzicem przyrodniego rodzeństwa z osoby x (np. macochą/ojczymem x-a).",
      options: [
        { val: "y jest drugim rodzicem przyrodniego rodzeństwa z osoby x (np. macochą/ojczymem x-a).", ok: true },
        { val: "y jest wujem lub ciotką osoby x (bratem/siostrą rodzica u).", why: "Wierzchołek z jest na DOLE (dzieckiem u oraz y), a nie na górze! Zatem u i y mają wspólne dziecko z (rodzeństwo przyrodnie x-a), a nie wspólnego rodzica." },
        { val: "x i y są rodzeństwem przyrodnim.", why: "x jest na dole (pokolenie dzieci), a y jest na górze (pokolenie rodziców)." },
        { val: "y jest dziadkiem lub babcią osoby x.", why: "Między x a y nie ma ścieżki pionowej długości 2 w górę – jest zygzak: w górę do rodzica u, w dół do rodzeństwa z i w górę do jego drugiego rodzica y." }
      ]
    },
    {
      id: "(e)",
      nodes: [{ x: 55, y: 110, lbl: "x" }, { x: 125, y: 110, lbl: "y" }, { x: 20, y: 30, lbl: "u" }, { x: 90, y: 30, lbl: "v" }, { x: 160, y: 30, lbl: "w" }],
      edges: [[0, 2], [0, 3], [1, 3], [1, 4]],
      formula: "∃u ∃v ∃w (u ≠ w ∧ r(x, u) ∧ r(x, v) ∧ r(y, v) ∧ r(y, w))",
      rel: "Rodzeństwo przyrodnie (mają jednego wspólnego rodzica v oraz różnych drugich rodziców u i w).",
      options: [
        { val: "Rodzeństwo przyrodnie (mają jednego wspólnego rodzica v oraz różnych drugich rodziców u i w).", ok: true },
        { val: "Rodzeństwo rodzone (mają oboje wspólnych rodziców).", why: "Na rysunku (e) w kształcie litery W tylko środkowy górny wierzchołek v jest wspólnym rodzicem x i y, natomiast u i w są różnymi drugimi rodzicami." },
        { val: "Kuzynostwo.", why: "Górne wierzchołki u, v, w są bezpośrednimi rodzicami x i y (1 krok w górę), a nie dziadkami." },
        { val: "Rodzice mający troje dzieci.", why: "x i y znajdują się w dolnym rzędzie (są dziećmi), a u, v, w w górnym rzędzie (są rodzicami)." }
      ]
    },
    {
      id: "(f)",
      nodes: [{ x: 90, y: 68, lbl: "x" }, { x: 90, y: 118, lbl: "y" }, { x: 28, y: 68, lbl: "u" }, { x: 28, y: 20, lbl: "v" }, { x: 152, y: 20, lbl: "w" }],
      edges: [[2, 3], [1, 2], [0, 3], [0, 4], [1, 4]],
      formula: "∃u ∃v ∃w (r(x, v) ∧ r(x, w) ∧ r(u, v) ∧ r(y, u) ∧ r(y, w))",
      rel: "x jest jednocześnie wujem/ciotką y-a (przez rodzeństwo u) ORAZ rodzeństwem przyrodnim y-a (przez wspólnego rodzica w)!",
      options: [
        { val: "x jest jednocześnie wujem/ciotką y-a (przez rodzeństwo u) ORAZ rodzeństwem przyrodnim y-a (przez wspólnego rodzica w)!", ok: true },
        { val: "x jest rodzicem y-a.", why: "Między y a x nie ma bezpośredniej krawędzi! Krawędzie z y prowadzą do u (lewy środek) oraz do w (prawa góra)." },
        { val: "x i y są kuzynami.", why: "y ma wspólnego rodzica w bezpośrednio z x-em, a drugim rodzicem y-a jest u (przyrodnie rodzeństwo x-a)." },
        { val: "x jest dziadkiem y-a.", why: "Dziadkiem y-a (rodzicem rodzica u) jest lewy górny wierzchołek v, natomiast x jest dzieckiem v oraz w." }
      ]
    }
  ];

  var ZAD5_ARITH = [
    {
      id: "(a) liczba parzysta",
      name: "parzysta(x) — „x jest liczbą parzystą”",
      def: "∃k (x = (1 + 1) · k)",
      note: "W języku {0, 1, +, ·, =, <, ≤} liczbę 2 zapisujemy jako term (1 + 1), czyli x = (1 + 1) · k (lub ∃k (x = k + k)).",
      options: [
        { val: "∃k (x = (1 + 1) · k)   [lub równoważnie: ∃k (x = k + k)]", ok: true },
        { val: "∀k (x = (1 + 1) · k)", why: "Kwantyfikator ogólny ∀k oznaczałby, że x jest równe 2·k dla KAŻDEJ liczby naturalnej k naraz (co jest niemożliwe!)." },
        { val: "x mod 2 = 0", why: "W podanym alfabecie arytmetyki {<, ≤, =, +, ·, 0, 1} nie ma symbolu funkcyjnego „mod” ani stałej „2” – trzeba je wyrazić przez ∃k i (1+1)·k!" },
        { val: "∃k (x = (1 + 1) + k)", why: "To oznaczałoby jedynie, że x ≥ 2 (x powstaje przez dodanie k do 2), a nie że x jest wielokrotnością 2!" }
      ]
    },
    {
      id: "(b) liczba kwadratowa",
      name: "kwadratowa(x) — „x jest kwadratem liczby naturalnej”",
      def: "∃k (x = k · k)",
      note: "Istnieje taka liczba naturalna k, że x jest iloczynem k przez samą siebie.",
      options: [
        { val: "∃k (x = k · k)", ok: true },
        { val: "∃k ∃m (x = k · m)", why: "Przy dwóch niezależnych zmiennych k i m iloczyn k·m daje dowolną liczbę (nawet dla m=1), a w kwadracie oba czynniki muszą być tą samą zmienną k!" },
        { val: "∀k (x = k · k)", why: "Musi istnieć jedna konkretna liczba k (∃k), której kwadratem jest x, a nie wszystkie liczby k." },
        { val: "∃k (x = (1 + 1) · k)", why: "To definicja liczby parzystej (2·k), a nie kwadratowej (k·k)." }
      ]
    },
    {
      id: "(c) dzielnik liczby",
      name: "dzielnik(x, y) — „x jest dzielnikiem liczby y (x | y)”",
      def: "∃k (y = x · k)",
      note: "Istnieje taka liczba naturalna k, przez którą można pomnożyć x, aby otrzymać y.",
      options: [
        { val: "∃k (y = x · k)", ok: true },
        { val: "∃k (x = y · k)", why: "Uwaga na kolejność! Jeśli x jest dzielnikiem y (np. 3 dzieli 12), to y = x · k (12 = 3 · 4), a nie x = y · k." },
        { val: "∀k (y = x · k)", why: "Mноżnik k jest konkretny dla danej pary (x, y), więc używamy kwantyfikatora szczegółowego ∃k." },
        { val: "x ≤ y", why: "Sam warunek x ≤ y nie gwarantuje podzielności (np. 3 ≤ 10, ale 3 nie dzieli 10)." }
      ]
    },
    {
      id: "(d) liczba pierwsza",
      name: "pierwsza(x) — „x jest liczbą pierwszą”",
      def: "(1 < x) ∧ ∀u ∀v (x = u · v ⇒ (u = 1 ∨ v = 1))",
      note: "Liczba większa od 1, której jedynymi rozkładami na iloczyn u·v są rozkłady trywialne (jeden z czynników jest równy 1).",
      options: [
        { val: "(1 < x) ∧ ∀u ∀v (x = u · v ⇒ (u = 1 ∨ v = 1))", ok: true },
        { val: "∀u ∀v (x = u · v ⇒ (u = 1 ∨ v = 1))", why: "Pułapka! Brakuje warunku (1 < x) – bez niego liczba x = 1 również spełniałaby ten warunek (1 = 1 · 1), a 1 nie jest liczbą pierwszą!" },
        { val: "(1 < x) ∧ ∃u ∃v (x = u · v ∧ (u = 1 ∨ v = 1))", why: "Każda liczba x > 1 ma rozkład trywialny x = 1 · x (więc ∃u ∃v jest prawdziwe także dla liczb złożonych, np. 6 = 1 · 6!). Warunek musi zachodzić dla KAŻDEGO rozkładu (∀u ∀v)!" },
        { val: "(1 < x) ∧ ¬∃u (dzielnik(u, x))", why: "Każda liczba dzieli się przez 1 i przez samą siebie, więc ¬∃u dzielnik(u, x) jest zawsze fałszywe." }
      ]
    },
    {
      id: "(e) liczby względnie pierwsze",
      name: "wzglednie_pierwsze(x, y) — „NWD(x, y) = 1”",
      def: "∀d ((dzielnik(d, x) ∧ dzielnik(d, y)) ⇒ d = 1)",
      note: "Każdy wspólny dzielnik d liczb x oraz y jest równy 1.",
      options: [
        { val: "∀d ((∃k (x = d · k) ∧ ∃m (y = d · m)) ⇒ d = 1)", ok: true },
        { val: "pierwsza(x) ∧ pierwsza(y)", why: "Liczby względnie pierwsze nie muszą być pierwsze! Np. 8 i 9 są liczbami złożonymi, ale są względnie pierwsze (ich jedynym wspólnym dzielnikiem jest 1)." },
        { val: "∃d (∃k (x = d · k) ∧ ∃m (y = d · m) ∧ d = 1)", why: "Liczba d = 1 dzieli każde dwie liczby (nawet 6 i 9), więc ∃d (... ∧ d = 1) jest zawsze prawdziwe! Potrzebny jest kwantyfikator ogólny ∀d." },
        { val: "¬(∃k (y = x · k) ∨ ∃m (x = y · m))", why: "Brak wzajemnej podzielności nie wystarcza – np. 6 nie dzieli 9 i 9 nie dzieli 6, ale nie są względnie pierwsze (wspólny dzielnik d = 3)." }
      ]
    },
    {
      id: "(f) największa liczba",
      name: "najwieksza(x) — „x jest największą liczbą (w zbiorze)”",
      def: "∀y (y ≤ x)",
      note: "Każda liczba y z zakresu dyskursu jest mniejsza lub równa x (w zbiorze всех liczb naturalnych ℕ takie x nie istnieje, czyli ¬∃x najwieksza(x)).",
      options: [
        { val: "∀y (y ≤ x)", ok: true },
        { val: "∃y (y ≤ x)", why: "Zapis ∃y (y ≤ x) oznacza tylko, że istnieje jakaś liczba nie większa od x (np. 0 ≤ x), co spełnia każda liczba naturalna!" },
        { val: "∀y (y < x)", why: "Pułapka! Dla y = x warunek x < x jest fałszywy, więc ∀y (y < x) wymagałoby, aby x była ostro większa od samej siebie! Trzeba użyć y ≤ x (lub y ≠ x ⇒ y < x)." },
        { val: "¬∃y (y ≤ x)", why: "To oznaczałoby, że żadna liczba nie jest mniejsza ani równa x (sprzeczność, bo x ≤ x)." }
      ]
    }
  ];

  // Generowanie zestawu (dla seed oraz preset: "base" lub "random")
  function generateSet(seed, mode, preset) {
    var r = rng(seed);
    var isBase = (mode === "playground" && preset === "base");

    // Wybor 3 z 5 zadan dla trybu Egzamin, lub wszystkie 5 dla Placu zabaw
    var allTaskNums = [1, 2, 3, 4, 5];
    var activeTaskNums = mode === "exam"
      ? shuffle(allTaskNums, r).slice(0, 3).sort(function (a, b) { return a - b; })
      : allTaskNums;

    var z1 = isBase ? ZAD1_POOL[0] : ZAD1_POOL[Math.floor(r() * ZAD1_POOL.length)];
    var z2Dom = isBase ? ZAD2_DOMAINS[0] : ZAD2_DOMAINS[Math.floor(r() * ZAD2_DOMAINS.length)];
    var z2Item = isBase ? z2Dom.items[0] : z2Dom.items[Math.floor(r() * z2Dom.items.length)];
    var z3 = isBase ? ZAD3_POOL[0] : ZAD3_POOL[Math.floor(r() * ZAD3_POOL.length)];
    var z4 = isBase ? ZAD4_POOL[0] : ZAD4_POOL[Math.floor(r() * ZAD4_POOL.length)];
    var z5Graph = isBase ? ZAD5_GRAPHS[0] : ZAD5_GRAPHS[Math.floor(r() * ZAD5_GRAPHS.length)];
    var z5Arith = isBase ? ZAD5_ARITH[0] : ZAD5_ARITH[Math.floor(r() * ZAD5_ARITH.length)];

    // Potasuj kolejnosc opcji wyboru deterministycznie wg ziarna
    return {
      seed: seed,
      mode: mode,
      preset: isBase ? "base" : "random",
      activeTasks: activeTaskNums,
      t1: {
        ref: z1.ref,
        s1_text: z1.s1_text,
        s1_consts: z1.s1_consts,
        s1_arity: z1.s1_arity,
        s1_formula: z1.s1_formula,
        s1_options: shuffle(z1.s1_options, r),
        s2_text: z1.s2_text,
        s2_quants: z1.s2_quants,
        s2_formula: z1.s2_formula,
        s2_options: shuffle(z1.s2_options, r)
      },
      t2: {
        domainName: z2Dom.name,
        id: z2Item.id,
        f1: z2Item.f1,
        f1_correct: z2Item.f1_correct,
        f1_options: shuffle(z2Item.f1_options, r),
        f2: z2Item.f2,
        f2_correct: z2Item.f2_correct,
        f2_demorgan: z2Item.f2_demorgan,
        f2_options: shuffle(z2Item.f2_options, r),
        f2_dm_options: shuffle(z2Item.f2_dm_options, r)
      },
      t3: {
        id: z3.id,
        t1_word: z3.t1_word,
        t1_desc: z3.t1_desc,
        t1_quant: z3.t1_quant,
        t1_gender: z3.t1_gender,
        t1_rel: z3.t1_rel,
        t1_display: z3.t1_display,
        t2_word: z3.t2_word,
        t2_desc: z3.t2_desc,
        t2_options: shuffle(z3.t2_options, r)
      },
      t4: {
        id: z4.id,
        word1: z4.word1,
        word2: z4.word2,
        why_options: shuffle(z4.why_options, r),
        def_prompt: z4.def_prompt,
        def_options: shuffle(z4.def_options, r)
      },
      t5: {
        graph: {
          id: z5Graph.id,
          nodes: z5Graph.nodes,
          edges: z5Graph.edges,
          formula: z5Graph.formula,
          rel: z5Graph.rel,
          options: shuffle(z5Graph.options, r)
        },
        arith: {
          id: z5Arith.id,
          name: z5Arith.name,
          def: z5Arith.def,
          note: z5Arith.note,
          options: shuffle(z5Arith.options, r)
        }
      }
    };
  }

  // ---- Funkcje sprawdzajace Zadania 1..5 ----
  function checkOpt(options, chosenVal, partLabel) {
    if (!chosenVal) return { ok: false, msg: partLabel + ": wybierz odpowiedź z listy." };
    for (var i = 0; i < options.length; i++) {
      if (options[i].val === chosenVal) {
        if (options[i].ok) return { ok: true, msg: "" };
        return { ok: false, msg: partLabel + ": " + options[i].why };
      }
    }
    return { ok: false, msg: partLabel + ": niepoprawna odpowiedź." };
  }

  function checkTask1(t1, ans) {
    if (!ans || !ans.consts || !ans.arity || !ans.f1 || !ans.f2) {
      return { ok: false, msg: "Uzupełnij wszystkie części Zadania 1 (liczbę stałych, arność predykatów oraz oba schematy zdań)." };
    }
    if (ans.consts !== t1.s1_consts) {
      return { ok: false, msg: "Część 1a: w zdaniu „" + t1.s1_text + "” liczba stałych indywiduowych (nazw własnych konkretnych obiektów) wynosi <b>" + t1.s1_consts + "</b> (wybrano " + ans.consts + ")." };
    }
    if (ans.arity !== t1.s1_arity) {
      return { ok: false, msg: "Część 1a: predykaty w zdaniu „" + t1.s1_text + "” są <b>" + (t1.s1_arity === "unarne" ? "1-argumentowe (unarne, np. Ssak(x))" : "2-argumentowe (binarne, np. Lubi(x, y))") + "</b>." };
    }
    var c1 = checkOpt(t1.s1_options, ans.f1, "Zdanie 1a");
    if (!c1.ok) return c1;
    var c2 = checkOpt(t1.s2_options, ans.f2, "Zdanie 1b");
    if (!c2.ok) return c2;
    return {
      ok: true,
      msg: "Brawo! Poprawnie określono stałe indywiduowe, arność predykatów oraz schematy: <code>" + t1.s1_formula + "</code> i <code>" + t1.s2_formula + "</code>."
    };
  }

  function checkTask2(t2, ans) {
    if (!ans || !ans.nl1 || !ans.nl2 || !ans.dm2) {
      return { ok: false, msg: "Wybierz tłumaczenie obu schematów na język naturalny oraz postać równoważną (prawo De Morgana)." };
    }
    var c1 = checkOpt(t2.f1_options, ans.nl1, "Schemat 2a");
    if (!c1.ok) return c1;
    var c2 = checkOpt(t2.f2_options, ans.nl2, "Schemat 2b");
    if (!c2.ok) return c2;
    var c3 = checkOpt(t2.f2_dm_options, ans.dm2, "Prawo De Morgana (2c)");
    if (!c3.ok) return c3;
    return {
      ok: true,
      msg: "Doskonale! Oba schematy kwantyfikatorowe zostały bezbłędnie przełożone na język naturalny wraz z przekształceniem De Morgana (<code>" + t2.f2_demorgan + "</code>)."
    };
  }

  function checkTask3(t3, ans) {
    if (!ans || !ans.quant || !ans.gender || !ans.rel || !ans.t2) {
      return { ok: false, msg: "Skonstruuj definicję w części 3a (kwantyfikator, warunek płci i układ predykatu rodzic) oraz wybierz definicję w części 3b." };
    }
    if (ans.quant !== t3.t1_quant) {
      var qWhy = t3.t1_quant === "none"
        ? "Definicja <code>" + t3.t1_word + "</code> dotyczy bezpośredniej relacji między x i y – nie potrzebuje dodatkowej osoby pośredniej u (wybierz: brak kwantyfikatora)."
        : "Definicja <code>" + t3.t1_word + "</code> wymaga osoby pośredniej u (rodzica łączącego pokolenia) – potrzebny jest kwantyfikator <b>∃u</b>!";
      return { ok: false, msg: "Część 3a (kwantyfikator): " + qWhy };
    }
    if (ans.gender !== t3.t1_gender) {
      return { ok: false, msg: "Część 3a (warunek płci): sprawdź, jakiej płci w definicji <code>" + t3.t1_word + "</code> musi być osoba x (oraz ewentualnie rodzic pośredni u)." };
    }
    if (ans.rel !== t3.t1_rel) {
      return { ok: false, msg: "Część 3a (kierunek predykatu rodzic): pamiętaj, że <code>rodzic(a, b)</code> oznacza „a jest rodzicem b”! Sprawdź, kto jest czyim rodzicem w <code>" + t3.t1_word + "</code>." };
    }
    var c2 = checkOpt(t3.t2_options, ans.t2, "Część 3b (" + t3.t2_word + ")");
    if (!c2.ok) return c2;
    return {
      ok: true,
      msg: "Świetnie! Obie definicje pokrewieństwa (<code>" + t3.t1_word + " ≡ " + t3.t1_display + "</code> oraz <code>" + t3.t2_word + "</code>) są w pełni poprawne."
    };
  }

  function checkTask4(t4, ans) {
    if (!ans || !ans.why || !ans.def) {
      return { ok: false, msg: "Wybierz uzasadnienie niewyrażalności w części 4a oraz definicję w rozszerzonym języku w części 4b." };
    }
    var c1 = checkOpt(t4.why_options, ans.why, "Uzasadnienie (4a)");
    if (!c1.ok) return c1;
    var c2 = checkOpt(t4.def_options, ans.def, "Definicja po rozszerzeniu języka (4b)");
    if (!c2.ok) return c2;
    return {
      ok: true,
      msg: "Znakomicie! Rozumiesz różnicę między relacjami biologicznymi a powinowactwem/obrzędem oraz potrafisz zdefiniować pojęcie po dodaniu predykatu <code>małżeństwo(u, v)</code>."
    };
  }

  function checkTask5(t5, ans) {
    if (!ans || !ans.graph || !ans.arith) {
      return { ok: false, msg: "Odpowiedz na pytanie dotyczące grafu pokrewieństwa r(x, y) w części 5a oraz wybierz definicję arytmetyczną w części 5b." };
    }
    var c1 = checkOpt(t5.graph.options, ans.graph, "Część 5a (Graf " + t5.graph.id + ")");
    if (!c1.ok) return c1;
    var c2 = checkOpt(t5.arith.options, ans.arith, "Część 5b (" + t5.arith.id + ")");
    if (!c2.ok) return c2;
    return {
      ok: true,
      msg: "Perfekcyjnie! Odczytałeś(aś) relację z grafu <code>" + t5.graph.formula + "</code> oraz zdefiniowałeś(aś) predykat arytmetyczny <code>" + t5.arith.def + "</code>."
    };
  }

  return {
    rng: rng,
    ZAD1_CATALOG: ZAD1_CATALOG,
    ZAD2_CATALOG: ZAD2_CATALOG,
    ZAD3_CATALOG: ZAD3_CATALOG,
    ZAD4_CATALOG: ZAD4_CATALOG,
    ZAD5_GRAPHS: ZAD5_GRAPHS,
    ZAD5_ARITH: ZAD5_ARITH,
    generateSet: generateSet,
    checkTask1: checkTask1,
    checkTask2: checkTask2,
    checkTask3: checkTask3,
    checkTask4: checkTask4,
    checkTask5: checkTask5
  };
})();
if (typeof module === "object" && module && module.exports && typeof window === "undefined") module.exports = PL;
"""

_PRED_UI_JS = r"""
(function () {
  var root = document.getElementById("__ROOT__");
  var CFG = __CFG__;
  var NS = "http://www.w3.org/2000/svg";
  function $(sel) { return root.querySelector(sel); }
  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  var RULES = {
    exam: "📏 <b>Tryb Egzamin (zasada 3 buziek 😀 = 3 pkt):</b> Na podstawie numeru zestawu program losuje <b>3 z 5 zadań</b> " +
          "z listy „Rachunek predykatów” wraz z losową inicjalizacją ich podpunktów. " +
          "🔒 Odpowiedzi <b>zatwierdzasz raz</b> – po zatwierdzeniu zobaczysz wynik (0–3 pkt) oraz szczegółowe wyjaśnienia. Kolejna próba = <b>🎲 Nowy zestaw</b>.",
    playground: "🔓 <b>Tryb Plac zabaw (wszystkie 5 zadań + pełne omówienie bazy):</b> Widzisz <b>wszystkie 5 zadań</b> jednocześnie! " +
          "Możesz sprawdzać odpowiedzi wielokrotnie (<b>✔ Sprawdź</b>), podejrzeć rozwiązania (<b>👁 Pokaż rozwiązanie</b>), " +
          "przełączać między <b>📌 Wersją bazową z listy zadań</b> a <b>🎲 Wariantami losowymi</b> oraz rozwinąć pod każdym zadaniem <b>📚 Pełny katalog rozwiązań wszystkich podpunktów (a–w, a–f, a–r)</b>."
  };

  var S = {
    mode: CFG.mode,
    seed: CFG.seed,
    preset: CFG.mode === "playground" ? "base" : "random",
    set: null,
    ans: { t1: {}, t2: {}, t3: {}, t4: {}, t5: {} },
    res: {},
    reveal: false,
    locked: false,
    confirm: false,
    note: "",
    openCatalog: {}
  };

  function exam() { return S.mode === "exam"; }
  function randomSeed() { return Math.floor(Math.random() * 100000); }

  function newSet(seed) {
    S.seed = seed;
    $(".pl-seed").value = seed;
    S.preset = exam() ? "random" : $(".pl-preset").value;
    S.set = PL.generateSet(S.seed, S.mode, S.preset);
    S.ans = { t1: {}, t2: {}, t3: {}, t4: {}, t5: {} };
    S.res = {};
    S.reveal = false;
    S.locked = false;
    S.confirm = false;
    S.note = "";
    $(".pl-show").textContent = "👁 Pokaż rozwiązanie";
    render();
  }

  function setMode(m) {
    if (S.mode === m) return;
    S.mode = m;
    if (m === "exam") {
      $(".pl-preset").value = "random";
      newSet(randomSeed());
      return;
    } else {
      $(".pl-preset").value = "base";
      newSet(S.seed);
      return;
    }
  }

  function drawKinshipSvg(g) {
    var s = "<svg viewBox='0 0 180 142' width='180' height='142' style='background:#fff;border:1px solid #ced4da;border-radius:6px;display:block'>";
    g.edges.forEach(function (e) {
      var n1 = g.nodes[e[0]], n2 = g.nodes[e[1]];
      s += "<line x1='" + n1.x + "' y1='" + n1.y + "' x2='" + n2.x + "' y2='" + n2.y + "' stroke='#343a40' stroke-width='2.4'/>";
    });
    g.nodes.forEach(function (n) {
      var isXY = (n.lbl === "x" || n.lbl === "y");
      var fill = n.lbl === "x" ? "#e03131" : (n.lbl === "y" ? "#f08c00" : "#495057");
      var r = isXY ? 12 : 9;
      s += "<circle cx='" + n.x + "' cy='" + n.y + "' r='" + r + "' fill='" + fill + "' stroke='#fff' stroke-width='1.8'/>";
      s += "<text x='" + n.x + "' y='" + (n.y + 4) + "' text-anchor='middle' font-size='" + (isXY ? 12 : 10) + "' font-weight='700' fill='#fff'>" + n.lbl + "</text>";
    });
    s += "<text x='90' y='136' text-anchor='middle' font-size='10.5' font-weight='700' fill='#495057'>Wykres " + g.id + " (góra = rodzic)</text>";
    s += "</svg>";
    return s;
  }

  function buildRadioList(options, curVal, groupClass) {
    return "<div class='pl-olist'>" + options.map(function (o, idx) {
      var checked = curVal === o.val ? " pl-opt-on" : "";
      return "<button type='button' class='pl-opt " + groupClass + checked + "' data-idx='" + idx + "'" +
        (S.locked ? " disabled" : "") + "><span class='pl-dot'></span><code>" + esc(o.val) + "</code></button>";
    }).join("") + "</div>";
  }

  function buildCatalogToggle(taskNum, title, innerHtml) {
    if (exam()) return "";
    var isOpen = !!S.openCatalog[taskNum];
    return "<div class='pl-cat-wrap'>" +
      "<button type='button' class='pl-cat-btn' data-cattask='" + taskNum + "'>" +
        (isOpen ? "🔽 Ukryj pełny katalog podpunktów: " : "📚 Pokaż wszystkie podpunkty bazowe z listy zadań i ich wyjaśnienia: ") +
        "<b>" + title + "</b>" +
      "</button>" +
      (isOpen ? "<div class='pl-cat-body'>" + innerHtml + "</div>" : "") +
    "</div>";
  }

  function renderTask1(container) {
    var T = S.set.t1, A = S.ans.t1, R = S.res.t1;
    var showSol = exam() ? (S.locked && R && !R.ok) : S.reveal;
    var card = document.createElement("div");
    card.className = "pl-tcard" + (R ? (R.ok ? " pl-tok" : " pl-tbad") : "");
    card.style.setProperty("--c", "#1971c2");

    var constBtns = ["0", "1", "2", "3", "4"].map(function (c) {
      var on = A.consts === c ? " pl-pill-on" : "";
      return "<button type='button' class='pl-pill pl-t1-const" + on + "' data-v='" + c + "'" + (S.locked ? " disabled" : "") + ">" +
        (c === "0" ? "0 (brak stałych)" : c) + "</button>";
    }).join("");

    var arityBtns = [
      { k: "unarne", lbl: "1-argumentowe (unarne, P/1)" },
      { k: "binarne", lbl: "2-argumentowe (binarne, R/2)" }
    ].map(function (a) {
      var on = A.arity === a.k ? " pl-pill-on" : "";
      return "<button type='button' class='pl-pill pl-t1-arity" + on + "' data-v='" + a.k + "'" + (S.locked ? " disabled" : "") + ">" + a.lbl + "</button>";
    }).join("");

    var catRows = PL.ZAD1_CATALOG.map(function (row) {
      return "<tr><td><b>" + row.id + "</b></td><td>" + esc(row.text) + "</td><td>" + esc(row.consts) +
        "</td><td><code>" + esc(row.preds) + "</code></td><td><code>" + esc(row.Formula || row.formula) +
        "</code><br><small style='color:#495057'>" + esc(row.note) + "</small></td></tr>";
    }).join("");
    var catTable = "<table class='pl-ctbl'><tr><th>Pkt</th><th>Zdanie w języku naturalnym</th><th>Stałe</th><th>Predykaty/arność</th><th>Schemat zdania i komentarz</th></tr>" + catRows + "</table>";

    card.innerHTML =
      "<div class='pl-thead'><span class='pl-tnum' style='background:#1971c2'>Zadanie 1</span>" +
      "<b>Formalizacja zdań: stałe indywiduowe, arność predykatów i kwantyfikatory</b>" +
      "<span class='pl-tag'>Wariant " + esc(T.ref) + "</span></div>" +
      "<div class='pl-subbox'>" +
        "<div><b>1a.</b> Rozważ zdanie: <span class='pl-quote'>„" + esc(T.s1_text) + "”</span></div>" +
        "<div class='pl-inline-q'><span>Liczba stałych indywiduowych w tym zdaniu:</span><div class='pl-pills'>" + constBtns + "</div></div>" +
        "<div class='pl-inline-q'><span>Argumentowość (arność) predykatów w tym zdaniu:</span><div class='pl-pills'>" + arityBtns + "</div></div>" +
        "<div style='margin-top:6px'>Wybierz poprawny schemat tego zdania w rachunku predykatów:</div>" +
        buildRadioList(T.s1_options, A.f1, "pl-t1-f1") +
      "</div>" +
      "<div class='pl-subbox' style='margin-top:8px'>" +
        "<div><b>1b.</b> Rozważ zdanie z kwantyfikatorem: <span class='pl-quote'>„" + esc(T.s2_text) + "”</span></div>" +
        "<div style='margin-top:4px'>Wybierz poprawny schemat tego zdania (uważaj na pułapki <code>∀ z ⇒</code> oraz <code>∃ z ∧</code>!):</div>" +
        buildRadioList(T.s2_options, A.f2, "pl-t1-f2") +
      "</div>" +
      (R ? "<div class='pl-tres'><span class='pl-face'>" + (R.ok ? "😀" : "😢") + "</span><span>" + R.msg + "</span></div>" : "") +
      (showSol ? "<div class='pl-sol'>✔ Poprawne odpowiedzi: <b>1a)</b> stałych: <b>" + T.s1_consts + "</b>, predykaty: <b>" + T.s1_arity +
        "</b>, formuła: <code>" + esc(T.s1_formula) + "</code> &nbsp;·&nbsp; <b>1b)</b> formuła: <code>" + esc(T.s2_formula) + "</code></div>" : "") +
      buildCatalogToggle(1, "Zadanie 1 – wszystkie 23 przykłady (a)–(w)", catTable);

    card.querySelectorAll(".pl-t1-const").forEach(function (b) {
      b.addEventListener("click", function () { A.consts = b.getAttribute("data-v"); delete S.res.t1; S.confirm = false; render(); });
    });
    card.querySelectorAll(".pl-t1-arity").forEach(function (b) {
      b.addEventListener("click", function () { A.arity = b.getAttribute("data-v"); delete S.res.t1; S.confirm = false; render(); });
    });
    card.querySelectorAll(".pl-t1-f1").forEach(function (b) {
      b.addEventListener("click", function () { A.f1 = T.s1_options[parseInt(b.getAttribute("data-idx"), 10)].val; delete S.res.t1; S.confirm = false; render(); });
    });
    card.querySelectorAll(".pl-t1-f2").forEach(function (b) {
      b.addEventListener("click", function () { A.f2 = T.s2_options[parseInt(b.getAttribute("data-idx"), 10)].val; delete S.res.t1; S.confirm = false; render(); });
    });
    container.appendChild(card);
  }

  function renderTask2(container) {
    var T = S.set.t2, A = S.ans.t2, R = S.res.t2;
    var showSol = exam() ? (S.locked && R && !R.ok) : S.reveal;
    var card = document.createElement("div");
    card.className = "pl-tcard" + (R ? (R.ok ? " pl-tok" : " pl-tbad") : "");
    card.style.setProperty("--c", "#9c36b5");

    var catRows = PL.ZAD2_CATALOG.map(function (row) {
      return "<tr><td><b>" + row.id + "</b></td><td><code>" + esc(row.schema) + "</code><br><small>De Morgan: <code>" + esc(row.equiv) + "</code></small></td>" +
        "<td><b>" + esc(row.nl) + "</b><br><small style='color:#495057'>" + esc(row.explain) + "</small></td></tr>";
    }).join("");
    var catTable = "<table class='pl-ctbl'><tr><th>Pkt</th><th>Schemat zdaniowy i postać równoważna</th><th>Zdanie w języku naturalnym (p=poeta, q=poemat, r=autor)</th></tr>" + catRows + "</table>";

    card.innerHTML =
      "<div class='pl-thead'><span class='pl-tnum' style='background:#9c36b5'>Zadanie 2</span>" +
      "<b>Odczytywanie schematów kwantyfikatorowych w języku naturalnym (p, q, r)</b>" +
      "<span class='pl-tag'>Podpunkty " + esc(T.id) + "</span></div>" +
      "<div class='pl-tdesc'>Przyjmijmy słownik predykatów: <b>" + esc(T.domainName) + "</b>.</div>" +
      "<div class='pl-subbox'>" +
        "<div><b>2a.</b> Które zdanie języka naturalnego odpowiada schematowi: <code class='pl-fhighlight'>" + esc(T.f1) + "</code>?</div>" +
        buildRadioList(T.f1_options, A.nl1, "pl-t2-nl1") +
      "</div>" +
      "<div class='pl-subbox' style='margin-top:8px'>" +
        "<div><b>2b.</b> Które zdanie języka naturalnego odpowiada schematowi z zanegowanym kwantyfikatorem: <code class='pl-fhighlight'>" + esc(T.f2) + "</code>?</div>" +
        buildRadioList(T.f2_options, A.nl2, "pl-t2-nl2") +
        "<div style='margin-top:8px'><b>2c. Prawo De Morgana dla kwantyfikatorów:</b> wskaż formułę logicznie równoważną powyższemu schematowi <code>" + esc(T.f2) + "</code> po wciągnięciu negacji do środka:</div>" +
        buildRadioList(T.f2_dm_options, A.dm2, "pl-t2-dm2") +
      "</div>" +
      (R ? "<div class='pl-tres'><span class='pl-face'>" + (R.ok ? "😀" : "😢") + "</span><span>" + R.msg + "</span></div>" : "") +
      (showSol ? "<div class='pl-sol'>✔ Poprawne odpowiedzi:<br><b>2a)</b> " + esc(T.f1_correct) +
        "<br><b>2b)</b> " + esc(T.f2_correct) + "<br><b>2c)</b> <code>" + esc(T.f2_demorgan) + "</code></div>" : "") +
      buildCatalogToggle(2, "Zadanie 2 – wszystkie 6 schematów (a)–(f) (poeta, poemat, autor)", catTable);

    card.querySelectorAll(".pl-t2-nl1").forEach(function (b) {
      b.addEventListener("click", function () { A.nl1 = T.f1_options[parseInt(b.getAttribute("data-idx"), 10)].val; delete S.res.t2; S.confirm = false; render(); });
    });
    card.querySelectorAll(".pl-t2-nl2").forEach(function (b) {
      b.addEventListener("click", function () { A.nl2 = T.f2_options[parseInt(b.getAttribute("data-idx"), 10)].val; delete S.res.t2; S.confirm = false; render(); });
    });
    card.querySelectorAll(".pl-t2-dm2").forEach(function (b) {
      b.addEventListener("click", function () { A.dm2 = T.f2_dm_options[parseInt(b.getAttribute("data-idx"), 10)].val; delete S.res.t2; S.confirm = false; render(); });
    });
    container.appendChild(card);
  }

  function renderTask3(container) {
    var T = S.set.t3, A = S.ans.t3, R = S.res.t3;
    var showSol = exam() ? (S.locked && R && !R.ok) : S.reveal;
    var card = document.createElement("div");
    card.className = "pl-tcard" + (R ? (R.ok ? " pl-tok" : " pl-tbad") : "");
    card.style.setProperty("--c", "#2f9e44");

    var quants = [
      { k: "none", lbl: "brak kwantyfikatora" },
      { k: "eu", lbl: "∃u (istnieje osoba pośrednia u)" }
    ].map(function (q) {
      var on = A.quant === q.k ? " pl-pill-on" : "";
      return "<button type='button' class='pl-pill pl-t3-q" + on + "' data-v='" + q.k + "'" + (S.locked ? " disabled" : "") + ">" + q.lbl + "</button>";
    }).join("");

    var genders = [
      { k: "m_x", lbl: "mężczyzna(x)" },
      { k: "not_m_x", lbl: "¬mężczyzna(x)" },
      { k: "m_x_not_m_u", lbl: "mężczyzna(x) ∧ ¬mężczyzna(u)" },
      { k: "m_x_m_u", lbl: "mężczyzna(x) ∧ mężczyzna(u)" }
    ].map(function (g) {
      var on = A.gender === g.k ? " pl-pill-on" : "";
      return "<button type='button' class='pl-pill pl-t3-g" + on + "' data-v='" + g.k + "'" + (S.locked ? " disabled" : "") + "><code>" + g.lbl + "</code></button>";
    }).join("");

    var rels = [
      { k: "r_xy", lbl: "rodzic(x, y)" },
      { k: "r_yx", lbl: "rodzic(y, x)" },
      { k: "r_xu_uy", lbl: "rodzic(x, u) ∧ rodzic(u, y)" },
      { k: "r_yu_ux", lbl: "rodzic(y, u) ∧ rodzic(u, x)" }
    ].map(function (rl) {
      var on = A.rel === rl.k ? " pl-pill-on" : "";
      return "<button type='button' class='pl-pill pl-t3-r" + on + "' data-v='" + rl.k + "'" + (S.locked ? " disabled" : "") + "><code>" + rl.lbl + "</code></button>";
    }).join("");

    var catRows = PL.ZAD3_CATALOG.map(function (row) {
      return "<tr><td><b>" + row.id + "</b></td><td><code>" + esc(row.word) + "</code></td><td><code>" + esc(row.def) +
        "</code><br><small style='color:#495057'>" + esc(row.note) + "</small></td></tr>";
    }).join("");
    var catTable = "<table class='pl-ctbl'><tr><th>Pkt</th><th>Pojęcie</th><th>Definicja za pomocą rodzic(x, y) i mężczyzna(x)</th></tr>" + catRows + "</table>";

    card.innerHTML =
      "<div class='pl-thead'><span class='pl-tnum' style='background:#2f9e44'>Zadanie 3</span>" +
      "<b>Definiowanie relacji pokrewieństwa za pomocą <code>rodzic(x, y)</code> i <code>mężczyzna(x)</code></b>" +
      "<span class='pl-tag'>" + esc(T.id) + "</span></div>" +
      "<div class='pl-tdesc'>Mamy wyłącznie dwa predykaty bazowe: <code>rodzic(a, b)</code> (<i>a jest rodzicem b</i>) oraz <code>mężczyzna(a)</code> (<i>a jest mężczyzną</i>).</div>" +
      "<div class='pl-subbox'>" +
        "<div><b>3a. Konstruktor definicji:</b> Zbuduj definicję predykatu <code class='pl-fhighlight'>" + esc(T.t1_word) + "</code> — " + esc(T.t1_desc) + ":</div>" +
        "<div class='pl-inline-q'><span>1) Kwantyfikator przed formułą:</span><div class='pl-pills'>" + quants + "</div></div>" +
        "<div class='pl-inline-q'><span>2) Warunek płci:</span><div class='pl-pills'>" + genders + "</div></div>" +
        "<div class='pl-inline-q'><span>3) Układ predykatów <code>rodzic</code>:</span><div class='pl-pills'>" + rels + "</div></div>" +
      "</div>" +
      "<div class='pl-subbox' style='margin-top:8px'>" +
        "<div><b>3b.</b> Wybierz pełną, ścisłą definicję predykatu <code class='pl-fhighlight'>" + esc(T.t2_word) + "</code> — " + esc(T.t2_desc) + ":</div>" +
        buildRadioList(T.t2_options, A.t2, "pl-t3-t2") +
      "</div>" +
      (R ? "<div class='pl-tres'><span class='pl-face'>" + (R.ok ? "😀" : "😢") + "</span><span>" + R.msg + "</span></div>" : "") +
      (showSol ? "<div class='pl-sol'>✔ Poprawne definicje:<br><b>3a)</b> <code>" + esc(T.t1_word) + " ≡ " + esc(T.t1_display) +
        "</code><br><b>3b)</b> <code>" + esc(T.t2_options.filter(function (o) { return o.ok; })[0].val) + "</code></div>" : "") +
      buildCatalogToggle(3, "Zadanie 3 – wszystkie 18 definicji pokrewieństwa (a)–(r)", catTable);

    card.querySelectorAll(".pl-t3-q").forEach(function (b) {
      b.addEventListener("click", function () { A.quant = b.getAttribute("data-v"); delete S.res.t3; S.confirm = false; render(); });
    });
    card.querySelectorAll(".pl-t3-g").forEach(function (b) {
      b.addEventListener("click", function () { A.gender = b.getAttribute("data-v"); delete S.res.t3; S.confirm = false; render(); });
    });
    card.querySelectorAll(".pl-t3-r").forEach(function (b) {
      b.addEventListener("click", function () { A.rel = b.getAttribute("data-v"); delete S.res.t3; S.confirm = false; render(); });
    });
    card.querySelectorAll(".pl-t3-t2").forEach(function (b) {
      b.addEventListener("click", function () { A.t2 = T.t2_options[parseInt(b.getAttribute("data-idx"), 10)].val; delete S.res.t3; S.confirm = false; render(); });
    });
    container.appendChild(card);
  }

  function renderTask4(container) {
    var T = S.set.t4, A = S.ans.t4, R = S.res.t4;
    var showSol = exam() ? (S.locked && R && !R.ok) : S.reveal;
    var card = document.createElement("div");
    card.className = "pl-tcard" + (R ? (R.ok ? " pl-tok" : " pl-tbad") : "");
    card.style.setProperty("--c", "#e8590c");

    var catRows = PL.ZAD4_CATALOG.map(function (row) {
      return "<tr><td><b>" + row.id + "</b></td><td><code>" + esc(row.word) + "</code></td><td>" + esc(row.reason) +
        "</td><td><code>" + esc(row.missing) + "</code><br><small>Po dodaniu: <code>" + esc(row.def_with_extra) + "</code></small></td></tr>";
    }).join("");
    var catTable = "<table class='pl-ctbl'><tr><th>Pkt</th><th>Słowo</th><th>Dlaczego NIE da się go zdefiniować w {rodzic, mężczyzna}?</th><th>Brakujący predykat i definicja</th></tr>" + catRows + "</table>";

    card.innerHTML =
      "<div class='pl-thead'><span class='pl-tnum' style='background:#e8590c'>Zadanie 4</span>" +
      "<b>Granice ekspresywności języka: czego NIE można zdefiniować i dlaczego?</b>" +
      "<span class='pl-tag'>" + esc(T.id) + "</span></div>" +
      "<div class='pl-subbox'>" +
        "<div><b>4a.</b> Dlaczego w języku z Zadania 3 (zawierającym wyłącznie predykaty <code>rodzic(x, y)</code> oraz <code>mężczyzna(x)</code>) <b>nie można</b> zdefiniować pojęć <code class='pl-fhighlight'>" + esc(T.word1) + "</code> oraz <code class='pl-fhighlight'>" + esc(T.word2) + "</code>?</div>" +
        buildRadioList(T.why_options, A.why, "pl-t4-why") +
      "</div>" +
      "<div class='pl-subbox' style='margin-top:8px'>" +
        "<div><b>4b.</b> " + esc(T.def_prompt) + "</div>" +
        buildRadioList(T.def_options, A.def, "pl-t4-def") +
      "</div>" +
      (R ? "<div class='pl-tres'><span class='pl-face'>" + (R.ok ? "😀" : "😢") + "</span><span>" + R.msg + "</span></div>" : "") +
      (showSol ? "<div class='pl-sol'>✔ Poprawne odpowiedzi:<br><b>4a)</b> " + esc(T.why_options.filter(function (o) { return o.ok; })[0].val) +
        "<br><b>4b)</b> <code>" + esc(T.def_options.filter(function (o) { return o.ok; })[0].val) + "</code></div>" : "") +
      buildCatalogToggle(4, "Zadanie 4 – wszystkie 6 niedefiniowalnych słów (a)–(f): ciotka, wujek, teściowa, zięć, kum, macocha", catTable);

    card.querySelectorAll(".pl-t4-why").forEach(function (b) {
      b.addEventListener("click", function () { A.why = T.why_options[parseInt(b.getAttribute("data-idx"), 10)].val; delete S.res.t4; S.confirm = false; render(); });
    });
    card.querySelectorAll(".pl-t4-def").forEach(function (b) {
      b.addEventListener("click", function () { A.def = T.def_options[parseInt(b.getAttribute("data-idx"), 10)].val; delete S.res.t4; S.confirm = false; render(); });
    });
    container.appendChild(card);
  }

  function renderTask5(container) {
    var T = S.set.t5, A = S.ans.t5, R = S.res.t5;
    var showSol = exam() ? (S.locked && R && !R.ok) : S.reveal;
    var card = document.createElement("div");
    card.className = "pl-tcard" + (R ? (R.ok ? " pl-tok" : " pl-tbad") : "");
    card.style.setProperty("--c", "#0ca678");

    var gRows = PL.ZAD5_GRAPHS.map(function (g) {
      return "<tr><td><b>" + g.id + "</b></td><td><code>" + esc(g.formula) + "</code></td><td><b>" + esc(g.rel) + "</b></td></tr>";
    }).join("");
    var aRows = PL.ZAD5_ARITH.map(function (a) {
      return "<tr><td><b>" + esc(a.id) + "</b></td><td><code>" + esc(a.def) + "</code></td><td>" + esc(a.note) + "</td></tr>";
    }).join("");
    var catTable =
      "<b>Część I: Grafy pokrewieństwa r(x, y) — rysunki (a)–(f):</b>" +
      "<table class='pl-ctbl' style='margin-bottom:8px'><tr><th>Wykres</th><th>Formuła logiczna</th><th>Kim są dla siebie x i y?</th></tr>" + gRows + "</table>" +
      "<b>Część II: Predykaty w języku arytmetyki liczb naturalnych (&lt;, ≤, =, +, ·, 0, 1) — podpunkty (a)–(f):</b>" +
      "<table class='pl-ctbl'><tr><th>Pojęcie</th><th>Definicja w arytmetyce pierwszego rzędu</th><th>Wyjaśnienie</th></tr>" + aRows + "</table>";

    card.innerHTML =
      "<div class='pl-thead'><span class='pl-tnum' style='background:#0ca678'>Zadanie 5</span>" +
      "<b>Grafy pokrewieństwa <code>r(x, y)</code> oraz język arytmetyki liczb naturalnych</b>" +
      "<span class='pl-tag'>Graf " + esc(T.graph.id) + " · " + esc(T.arith.id) + "</span></div>" +
      "<div class='pl-subbox'>" +
        "<div style='display:flex;flex-wrap:wrap;gap:12px;align-items:center'>" +
          drawKinshipSvg(T.graph) +
          "<div style='flex:1 1 320px'>" +
            "<div><b>5a. Graf pokrewieństwa " + esc(T.graph.id) + ":</b> Krawędź łącząca dolny wierzchołek <i>a</i> z górnym wierzchołkiem <i>b</i> oznacza <code>r(a, b)</code>: <i>„rodzicem a jest b”</i> (wierzchołek wyżej to rodzic wierzchołka niżej).</div>" +
            "<div style='margin-top:4px;font-size:12.5px;color:#495057'>Schemat grafu: <code>" + esc(T.graph.formula) + "</code></div>" +
            "<div style='margin-top:6px'><b>Kim są dla siebie osoby <span style='color:#e03131'>x</span> oraz <span style='color:#f08c00'>y</span> na tym rysunku?</b></div>" +
          "</div>" +
        "</div>" +
        buildRadioList(T.graph.options, A.graph, "pl-t5-graph") +
      "</div>" +
      "<div class='pl-subbox' style='margin-top:8px'>" +
        "<div><b>5b. Język arytmetyki liczb naturalnych (<code>&lt;, ≤, =, +, ·, 0, 1</code>):</b> Wskaż poprawną definicję predykatu <code class='pl-fhighlight'>" + esc(T.arith.name) + "</code>:</div>" +
        buildRadioList(T.arith.options, A.arith, "pl-t5-arith") +
      "</div>" +
      (R ? "<div class='pl-tres'><span class='pl-face'>" + (R.ok ? "😀" : "😢") + "</span><span>" + R.msg + "</span></div>" : "") +
      (showSol ? "<div class='pl-sol'>✔ Poprawne odpowiedzi:<br><b>5a)</b> " + esc(T.graph.rel) +
        "<br><b>5b)</b> <code>" + esc(T.arith.def) + "</code> — " + esc(T.arith.note) + "</div>" : "") +
      buildCatalogToggle(5, "Zadanie 5 – wszystkie 6 grafów pokrewieństwa (a)–(f) + 6 predykatów arytmetycznych (a)–(f)", catTable);

    card.querySelectorAll(".pl-t5-graph").forEach(function (b) {
      b.addEventListener("click", function () { A.graph = T.graph.options[parseInt(b.getAttribute("data-idx"), 10)].val; delete S.res.t5; S.confirm = false; render(); });
    });
    card.querySelectorAll(".pl-t5-arith").forEach(function (b) {
      b.addEventListener("click", function () { A.arith = T.arith.options[parseInt(b.getAttribute("data-idx"), 10)].val; delete S.res.t5; S.confirm = false; render(); });
    });
    container.appendChild(card);
  }

  function isTaskComplete(num) {
    if (num === 1) return !!(S.ans.t1.consts && S.ans.t1.arity && S.ans.t1.f1 && S.ans.t1.f2);
    if (num === 2) return !!(S.ans.t2.nl1 && S.ans.t2.nl2 && S.ans.t2.dm2);
    if (num === 3) return !!(S.ans.t3.quant && S.ans.t3.gender && S.ans.t3.rel && S.ans.t3.t2);
    if (num === 4) return !!(S.ans.t4.why && S.ans.t4.def);
    if (num === 5) return !!(S.ans.t5.graph && S.ans.t5.arith);
    return false;
  }

  function runCheckForTask(num) {
    if (num === 1) S.res.t1 = PL.checkTask1(S.set.t1, S.ans.t1);
    if (num === 2) S.res.t2 = PL.checkTask2(S.set.t2, S.ans.t2);
    if (num === 3) S.res.t3 = PL.checkTask3(S.set.t3, S.ans.t3);
    if (num === 4) S.res.t4 = PL.checkTask4(S.set.t4, S.ans.t4);
    if (num === 5) S.res.t5 = PL.checkTask5(S.set.t5, S.ans.t5);
  }

  function checkAll() {
    var active = S.set.activeTasks;
    if (exam()) {
      if (S.locked) return;
      var missing = active.filter(function (num) { return !isTaskComplete(num); })
                          .map(function (num) { return "Zadanie " + num; });
      if (missing.length && !S.confirm) {
        S.confirm = true;
        S.note = "⚠️ Niekompletne odpowiedzi w: " + missing.join(", ") + ". Po zatwierdzeniu w trybie egzaminu nie będzie można ich zmienić – kliknij jeszcze raz, aby zatwierdzić mimo to.";
        render();
        return;
      }
      S.locked = true;
      S.confirm = false;
    }
    active.forEach(runCheckForTask);
    S.note = "";
    render();
  }

  function render() {
    root.querySelectorAll(".pl-mode button").forEach(function (b) {
      b.className = b.getAttribute("data-mode") === S.mode ? "pl-on" : "";
    });
    $(".pl-preset-wrap").style.display = exam() ? "none" : "";
    $(".pl-rule").innerHTML = RULES[S.mode];

    var active = S.set.activeTasks;
    $(".pl-info").innerHTML = exam()
      ? "🎯 <b>Wylosowane 3 zadania egzaminacyjne (z 5) dla zestawu #" + S.seed + ":</b> " +
        active.map(function (n) { return "<span class='pl-ibadge'>Zadanie " + n + "</span>"; }).join(" ")
      : "🔓 <b>Aktywne wszystkie zadania (1–5)</b> &nbsp;·&nbsp; Wariant: <b>" +
        (S.preset === "base" ? "📌 Przypadki bazowe z listy zadań + pełny katalog rozwiązań" : "🎲 Losowe warianty (zestaw #" + S.seed + ")") + "</b>";

    var box = $(".pl-tasks");
    box.innerHTML = "";
    active.forEach(function (num) {
      if (num === 1) renderTask1(box);
      if (num === 2) renderTask2(box);
      if (num === 3) renderTask3(box);
      if (num === 4) renderTask4(box);
      if (num === 5) renderTask5(box);
    });

    box.querySelectorAll(".pl-cat-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        var tn = b.getAttribute("data-cattask");
        S.openCatalog[tn] = !S.openCatalog[tn];
        render();
      });
    });

    $(".pl-note").textContent = S.note;

    var total = active.length;
    var nOk = active.filter(function (num) { return S.res["t" + num] && S.res["t" + num].ok; }).length;
    var anyChecked = active.some(function (num) { return S.res["t" + num]; });
    var allOk = nOk === total;

    var praise = "🎉 <b>Wszystkie zadania (" + nOk + " / " + total + ") rozwiązane bezbłędnie!</b> " +
      "Świetnie opanowałeś(aś) formalizację zdań, kwantyfikatory, definiowanie relacji oraz badanie ekspresywności języka logiki predykatów.";

    $(".pl-summary").innerHTML = exam()
      ? (S.locked ? "📊 Wynik egzaminu: <b>" + nOk + " / " + total + "</b>. " + (allOk ? praise : "") +
                    "<br>Chcesz wylosować kolejne 3 zadania? Kliknij <b>🎲 Nowy zestaw</b>. Pełne omówienie wszystkich 5 zadań i ich wszystkich podpunktów znajdziesz w trybie <b>🔓 Plac zabaw</b>." : "")
      : (allOk ? praise : (anyChecked ? "Wynik bieżący: <b>" + nOk + " / " + total + "</b>. Popraw zadania oznaczone na czerwono i kliknij <b>✔ Sprawdź</b> ponownie." : ""));

    var cb = $(".pl-check");
    cb.textContent = !exam() ? "✔ Sprawdź wszystkie (" + total + ")" : S.locked ? "🔒 Zatwierdzone"
                   : S.confirm ? "🔒 Tak, zatwierdź mimo to" : "🔒 Zatwierdź odpowiedzi (3 zadania)";
    cb.disabled = exam() && S.locked;
    $(".pl-show").style.display = exam() ? "none" : "";
  }

  $(".pl-new").addEventListener("click", function () { newSet(randomSeed()); });
  $(".pl-seed").addEventListener("change", function () { newSet(parseInt(this.value, 10) || 0); });
  $(".pl-preset").addEventListener("change", function () { newSet(S.seed); });
  $(".pl-check").addEventListener("click", checkAll);
  $(".pl-show").addEventListener("click", function () {
    S.reveal = !S.reveal;
    this.textContent = S.reveal ? "🙈 Ukryj rozwiązanie" : "👁 Pokaż rozwiązanie";
    render();
  });
  root.querySelectorAll(".pl-mode button").forEach(function (b) {
    b.addEventListener("click", function () { setMode(b.getAttribute("data-mode")); });
  });

  newSet(CFG.seed);
})();
"""

_PRED_CSS = r"""
<style>
.pl-card{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#212529;background:#ffffff;
  border:1px solid #ced4da;border-radius:10px;padding:14px 16px;max-width:1080px;font-size:13.5px;line-height:1.45}
.pl-card *{box-sizing:border-box}
.pl-card h4{margin:0;font-size:17px;color:#212529}
.pl-top{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;justify-content:space-between;margin-bottom:8px}
.pl-mode{display:inline-flex;border:1px solid #adb5bd;border-radius:8px;overflow:hidden}
.pl-card .pl-mode button{border:none;border-radius:0;background:#f8f9fa;padding:5px 12px;font-size:13.5px}
.pl-card .pl-mode button + button{border-left:1px solid #adb5bd}
.pl-card .pl-mode button.pl-on{background:#343a40;color:#fff;font-weight:700}
.pl-controls{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin-bottom:6px}
.pl-controls label{display:flex;gap:6px;align-items:center;font-weight:600;color:#212529}
.pl-card select,.pl-card input,.pl-card button{font-size:13.5px;padding:4px 10px;border:1px solid #adb5bd;border-radius:6px;
  background:#f8f9fa;color:#212529;cursor:pointer}
.pl-card select,.pl-card input{background:#fff}
.pl-card input.pl-seed{width:95px}
.pl-card button:hover:not(:disabled){background:#e9ecef}
.pl-card button:disabled{opacity:0.55;cursor:default}
.pl-rule{background:#f1f3f5;border-radius:6px;padding:7px 11px;margin:6px 0;color:#343a40;font-size:13px}
.pl-info{background:#f8f9fa;border:1px solid #e9ecef;border-radius:6px;padding:6px 10px;margin:6px 0;font-size:13px}
.pl-ibadge{display:inline-block;background:#343a40;color:#fff;font-weight:700;font-size:12px;padding:1px 8px;border-radius:10px;margin-left:4px}
.pl-tasks{display:flex;flex-direction:column;gap:12px;margin-top:8px}
.pl-tcard{border:2px solid #dee2e6;border-left:6px solid var(--c);border-radius:9px;padding:10px 12px;background:#fff}
.pl-tcard.pl-tok{border-color:#2f9e44;background:#ebfbee}
.pl-tcard.pl-tbad{border-color:#e03131;background:#fff5f5}
.pl-thead{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;font-size:14.5px}
.pl-tnum{color:#fff;font-size:12px;font-weight:700;padding:2px 8px;border-radius:6px}
.pl-tag{margin-left:auto;font-size:11.5px;font-weight:700;color:#495057;background:#e9ecef;border-radius:10px;padding:2px 8px}
.pl-tdesc{font-size:13px;color:#343a40;margin-bottom:6px}
.pl-subbox{background:#f8f9fa;border:1px solid #e9ecef;border-radius:7px;padding:8px 10px}
.pl-quote{font-weight:700;color:#1864ab;background:#e7f5ff;padding:1px 6px;border-radius:4px}
.pl-fhighlight{font-weight:700;color:#212529;background:#fff3bf;padding:2px 6px;border-radius:4px;border:1px solid #fcc419}
.pl-inline-q{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;margin-top:6px;padding-top:4px;border-top:1px dashed #dee2e6}
.pl-pills{display:flex;flex-wrap:wrap;gap:5px}
.pl-card button.pl-pill{padding:3px 10px;font-size:12.5px;border-radius:14px;background:#fff;font-weight:600}
.pl-card button.pl-pill.pl-pill-on{background:#212529;border-color:#212529;color:#fff}
.pl-olist{display:flex;flex-direction:column;gap:5px;margin-top:6px}
.pl-card button.pl-opt{display:flex;align-items:center;gap:8px;text-align:left;width:100%;padding:6px 10px;background:#fff;
  border:1.5px solid #ced4da;border-radius:7px;font-size:13px;line-height:1.35}
.pl-card button.pl-opt:hover:not(:disabled){background:#f1f3f5;border-color:#868e96}
.pl-card button.pl-opt.pl-opt-on{background:#e7f5ff;border-color:#1971c2;font-weight:600}
.pl-dot{width:13px;height:13px;border-radius:50%;border:2px solid #868e96;flex:none}
.pl-opt-on .pl-dot{border-color:#1971c2;background:#1971c2}
.pl-tres{margin-top:8px;display:flex;align-items:center;gap:8px;color:#212529;font-size:13px;background:#fff;padding:6px 8px;border-radius:6px;border:1px solid #dee2e6}
.pl-face{font-size:24px;line-height:1;flex:none}
.pl-sol{margin-top:6px;padding:6px 8px;background:#fff9db;border-left:4px solid #f08c00;border-radius:4px;color:#212529;font-size:12.5px}
.pl-cat-wrap{margin-top:8px}
.pl-card button.pl-cat-btn{width:100%;text-align:left;background:#f1f3f5;border:1px dashed #adb5bd;padding:5px 10px;font-size:12.5px;color:#212529}
.pl-cat-body{margin-top:6px;max-height:360px;overflow-y:auto;border:1px solid #ced4da;border-radius:6px;background:#fff;padding:6px}
.pl-ctbl{width:100%;border-collapse:collapse;font-size:12px}
.pl-ctbl th,.pl-ctbl td{border:1px solid #dee2e6;padding:4px 6px;text-align:left;vertical-align:top}
.pl-ctbl th{background:#e9ecef;font-weight:700;position:sticky;top:0}
.pl-actions{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap;align-items:center}
.pl-card button.pl-check{background:#2f9e44;border-color:#2b8a3e;color:#fff;font-weight:700;padding:6px 14px}
.pl-card button.pl-check:hover:not(:disabled){background:#2b8a3e}
.pl-note{color:#e8590c;min-height:18px;font-size:13px;margin-top:6px}
.pl-summary{margin-top:6px;color:#212529;min-height:20px;font-size:13.5px}
</style>
"""

_PRED_HTML = r"""
<div class="pl-card" id="__ROOT__">
  <div class="pl-top">
    <h4>🧠 Ćwiczenie: Rachunek predykatów – pierwsze 5 zadań</h4>
    <div class="pl-mode">
      <button type="button" data-mode="exam">📝 Egzamin (3 losowe z 5)</button>
      <button type="button" data-mode="playground">🔓 Plac zabaw (wszystkie 5 + baza)</button>
    </div>
  </div>
  <div class="pl-controls">
    <label class="pl-preset-wrap">Wariant zadań: <select class="pl-preset">
      <option value="base">📌 Wersja bazowa (z listy zadań + pełny katalog)</option>
      <option value="random">🎲 Wariant losowy (według numeru zestawu)</option>
    </select></label>
    <label>Numer zestawu (seed): <input class="pl-seed" type="number" min="0" step="1"></label>
    <button type="button" class="pl-new">🎲 Nowy zestaw</button>
  </div>
  <div class="pl-rule"></div>
  <div class="pl-info"></div>
  <div class="pl-tasks"></div>
  <div class="pl-note"></div>
  <div class="pl-actions">
    <button type="button" class="pl-check">🔒 Zatwierdź odpowiedzi</button>
    <button type="button" class="pl-show">👁 Pokaż rozwiązanie</button>
  </div>
  <div class="pl-summary"></div>
</div>
"""


def build_predicates_html(seed: int | None = None, mode: str = "exam") -> str:
    """Buduje samodzielny widget HTML/SVG/JS z cwiczeniem z rachunku predykatow (Zadania 1-5)."""
    if mode not in MODES:
        raise ValueError(f"mode musi byc jednym z {MODES}")
    if seed is None:
        seed = random.randrange(100000)
    root = "pl-" + uuid.uuid4().hex[:10]
    cfg = json.dumps({"seed": int(seed), "mode": mode})
    ui = _PRED_UI_JS.replace("__ROOT__", root).replace("__CFG__", cfg)
    return (
        _PRED_CSS
        + _PRED_HTML.replace("__ROOT__", root)
        + "<script>(function(){\n"
        + _PRED_LOGIC_JS
        + "\n"
        + ui
        + "\n})();</script>"
    )


def predicates_exercise(seed: int | None = None, mode: str = "exam"):
    """Wyswietla interaktywne cwiczenie z rachunku predykatow (pierwsze 5 zadan):
    - mode='exam': losuje 3 z 5 zadan (3 buzki 😀) z losowa inicjalizacja dla podanego seed,
    - mode='playground': pokazuje wszystkie 5 zadan wraz z pelnym katalogiem przypadkow bazowych."""
    from IPython.display import HTML, display
    display(HTML(build_predicates_html(seed=seed, mode=mode)))
