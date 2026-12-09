"""make_plain.py -- ASCII plain-text version of response_r2.tex for the Editorial Manager box.

pandoc renders the LaTeX letter; the calibration table (multicolumn and makecell cells) is first
rewritten as a flat tabular, and the remaining Unicode is mapped to ASCII.
"""
import collections
import re
import subprocess
import sys

SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()

# macros and environments that pandoc does not know
s = re.sub(r"\\newenvironment\{reviewer\}.*\n", "", s)
s = re.sub(r"\\newcommand\{\\(resp|chg)\}.*\n", "", s)
s = s.replace(r"\resp", r"\par\noindent\textbf{Response.}~")
s = s.replace(r"\chg", r"\par\noindent\textbf{Changes in the manuscript.}~")
s = s.replace(r"\noindent{", "{")  # pandoc drops a group that follows \noindent
s = s.replace(r"\begin{reviewer}", r"\begin{quote}").replace(r"\end{reviewer}", r"\end{quote}")

# flatten the calibration table: one metric column instead of group rows, no makecell
a = s.index(r"Contrast (positive = worse)")
t0 = s.rindex(r"\begin{tabular}", 0, a)
t1 = s.index(r"\end{tabular}", a) + len(r"\end{tabular}")
rows, metric = [], None
for line in s[a:t1].splitlines()[1:]:
    m = re.match(r"\\multicolumn\{4\}\{@\{\}l\}\{\\emph\{([^}]*)\}\} \\\\", line)
    if m:
        metric = m.group(1)
        continue
    if "&" in line and metric:
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        cells = [re.sub(r"\\makecell\{(.*)\\\\(.*)\}", r"\1 \2", c) for c in cells]
        rows.append(f"{metric} & " + " & ".join(cells) + r" \\")
flat = ("\\begin{tabular}{llccc}\n\\toprule\nMetric & Contrast (positive = worse) & Core, 4 models & "
        "Core, 6 models & Extended, 4 models \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
s = s[:t0] + flat + s[t1:]
s = re.sub(r"\\makecell\{([^{}]*)\}", lambda m: m.group(1).replace("\\\\", " "), s)

txt = subprocess.run(["pandoc", "-f", "latex", "-t", "plain", "--wrap=auto", "--columns=90"],
                     input=s, capture_output=True, text=True, check=True).stdout

SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
txt = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "^" + m.group(0).translate(SUP), txt)
MAP = {"“": '"', "”": '"', "’": "'", "‘": "'", "–": "-", "—": " -- ", "−": "-", "×": "x", "≤": "<=",
       "≥": ">=", "±": "+/-", "Δ": "Delta", "…": "...", "α": "alpha", "γ": "gamma", "λ": "lambda",
       "χ": "chi", "√": "sqrt", "≈": "~", "·": "*", "→": "->", "∼": "~", "ρ": "rho",
       "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u2004": " ", "\u2005": " ", "\u2006": " "}
for k, v in MAP.items():
    txt = txt.replace(k, v)
# pandoc writes a unary sign in math as " + 0.0043": close it up
txt = re.sub(r"(?<=[\s(\[,])([+-]) (?=\d)", r"\1", txt)
txt = re.sub(r"= {2,}([+-]\d)", r"= \1", txt)
txt = re.sub(r"\(\s+([+-]\d)", r"(\1", txt)
left = collections.Counter(c for c in txt if ord(c) > 127)
assert not left, left
open(OUT, "w", encoding="ascii").write(txt)
print(OUT, len(txt.splitlines()), "lines")
