"""
Case study: sorting the files of a real software tree by size.

Data: the sizes (bytes) of all 81,703 regular files in the Linux kernel
source tree, tag v6.6, in the order in which they appear in the release
archive. The list is in linux_v6.6_file_sizes.txt; to rebuild it:

  curl -sL https://codeload.github.com/torvalds/linux/tar.gz/refs/tags/v6.6 \
    | tar -tvzf - | awk '$1 ~ /^-/ {print $3}' > linux_v6.6_file_sizes.txt

The timing protocol is the one of code.py (same functions, 20 repetitions,
shuffled order, input copy and validation outside the timer, garbage
collector off). The script writes two LaTeX files for the paper:

  tables/case_study.tex   rows of the case-study table
  tables/case_macros.tex  numbers quoted in the text

Run from the folder that contains code.py:   python case_study.py
then copy the two files into the Overleaf project's tables/ folder.
"""
import gc, math, random, statistics, time, json
from pathlib import Path
import code as bench   # the benchmark script (code.py) in this folder

H = 0.66              # overhead fitted in the main benchmark
REPEATS = 20
DATA = Path(__file__).with_name("linux_v6.6_file_sizes.txt")
OUT = Path(__file__).with_name("tables"); OUT.mkdir(exist_ok=True)

sizes = [int(line) for line in DATA.open()]
bench.check_input(sizes, 1)          # validation, outside every timer
expected = sorted(sizes)
n = len(sizes)

ALG = [(name, f, mut) for name, f, mut in bench.ALGORITHMS]
SHORT = {"Radix 1-bit": "R1", "Radix 2-bit": "R2", "Radix 3-bit": "R3",
         "Compartment 1-bit": "C1", "Compartment 2-bit": "C2",
         "Compartment 3-bit": "C3", "Quick Sort": "QS", "Merge Sort": "MS",
         "Python sorted": "PS"}

# warm-up
for name, f, mut in ALG:
    v = sizes[:]; r = f(v)
    assert (v if mut else r) == expected, name

times = {SHORT[nm]: [] for nm, _, _ in ALG}
rng = random.Random(12346)
gc.collect(); gc.disable()
try:
    for rep in range(REPEATS):
        order = ALG[:]; rng.shuffle(order)
        for name, f, mut in order:
            v = r = None
            v = sizes[:]
            t0 = time.perf_counter_ns(); r = f(v); t1 = time.perf_counter_ns()
            assert (v if mut else r) == expected, name
            times[SHORT[name]].append((t1 - t0) / 1e6)
finally:
    gc.enable()
med = {a: statistics.median(t) for a, t in times.items()}

# pass-count model (Eq. (3)-(4) of the paper)
groups = {}
for x in sizes:
    if x:
        groups.setdefault(x.bit_length(), []).append(x)
w = max(sizes).bit_length()
rows, macros = [], {}
for d in (1, 2, 3):
    c = math.ceil(w / d)
    m = sum(len(g) * math.ceil((b - 1) / d) for b, g in groups.items()
            if len(g) > 1 and min(g) != max(g)) / n
    pred = c / (m + H)
    obs = med[f"R{d}"] / med[f"C{d}"]
    rows.append(f"{d}-bit & {c} & {m:.2f} & {pred:.2f} & "
                f"{med[f'R{d}']:.1f} & {med[f'C{d}']:.1f} & \\textbf{{{obs:.2f}}} \\\\")
    for k, v in (("C", c), ("M", f"{m:.2f}"), ("Pred", f"{pred:.2f}"), ("Obs", f"{obs:.2f}"),
                 ("R", f"{med[f'R{d}']:.1f}"), ("Cmp", f"{med[f'C{d}']:.1f}")):
        macros[f"cs{k}{'ABC'[d-1]}"] = v
best_hw = min(["R1", "R2", "R3", "C1", "C2", "C3", "QS", "MS"], key=med.get)
share = max(len(g) for g in groups.values()) / n
macros.update(csN=f"{n:,}".replace(",", "{,}"), csW=w, csMedianBits=statistics.median(x.bit_length() for x in sizes if x),
              csMaxMB=f"{max(sizes)/1e6:.1f}", csMedianKB=f"{statistics.median(sizes)/1e3:.1f}",
              csQS=f"{med['QS']:.1f}", csMS=f"{med['MS']:.1f}", csPS=f"{med['PS']:.1f}",
              csBest=best_hw, csCthreeVsQS=f"{med['QS']/med['C3']:.2f}",
              csPSvsCthree=f"{med['C3']/med['PS']:.1f}",
              csLargestShare=f"{100*share:.1f}",
              csShortBits=w - 8,
              csShortShare=f"{100*sum(len(g) for b,g in groups.items() if b<=w-8)/n:.1f}",
              csG=len(groups))
ratios = [float(macros[f"csObs{L}"]) / float(macros[f"csPred{L}"]) for L in "ABC"]
lo, hi = min(ratios), max(ratios)
if lo > 1.02:
    sent = (f"The measured gain is larger than predicted at every digit width "
            f"(observed/predicted {lo:.2f}--{hi:.2f}), so for this input the model is conservative.")
elif hi < 0.98:
    sent = (f"The measured gain is smaller than predicted at every digit width "
            f"(observed/predicted {lo:.2f}--{hi:.2f}).")
else:
    sent = (f"Observed and predicted speedups agree to within "
            f"{100*max(abs(lo-1),abs(hi-1)):.0f}\\% at every digit width.")
macros["csModelSentence"] = sent
(OUT / "case_study.tex").write_text("\n".join(rows) + "\n")
(OUT / "case_macros.tex").write_text(
    "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")
json.dump({"median_ms": med, "macros": macros}, open(OUT / "case_study.json", "w"), indent=1)
for r in rows: print(r)
print({a: round(t, 1) for a, t in med.items()})
