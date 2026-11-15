"""Build the ICML-format paper (icml/main.tex) from the TMLR source (../main.tex), so the two never diverge.
usage (from paper/icml): python build_from_tmlr.py && pdflatex main && bibtex main && pdflatex main && pdflatex main"""
import re
src = open("../main.tex").read()
pre_icml = open("preamble.tex").read()
title = re.search(r"\\title\{(.*?)\}\n", src).group(1)
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", src, re.S).group(1).strip()
teaser_cap = re.search(r"\\captionof\{figure\}\{(.*?)\}\n\\label\{fig:teaser\}", src, re.S).group(1)
body = src[src.index("\\section{Introduction}"): src.index("\\bibliography{references}")]
app = src[src.index("\\appendix") + len("\\appendix"): src.index("\\end{document}")]


def fix(s):
    s = s.replace("{figs/", "{../figs/")
    s = s.replace("\\resizebox{0.7\\linewidth}{!}", "\\resizebox{\\columnwidth}{!}")
    s = s.replace("\\includegraphics[width=0.56\\linewidth]", "\\includegraphics[width=\\columnwidth]")
    return s


def widen(s):
    # full-width figures and wide tables span both columns
    def fig(m):
        blk = m.group(0)
        return blk.replace("\\begin{figure}", "\\begin{figure*}").replace("\\end{figure}", "\\end{figure*}") \
            if "width=\\linewidth" in blk else blk
    s = re.sub(r"\\begin\{figure\}\[t\].*?\\end\{figure\}", fig, s, flags=re.S)

    def tab(m):
        return m.group(0).replace("\\begin{table}", "\\begin{table*}").replace("\\end{table}", "\\end{table*}")
    return re.sub(r"\\begin\{table\}\[t\].*?\\end\{table\}", tab, s, flags=re.S)


out = pre_icml + "\n\\begin{document}\n\n\\twocolumn[\n  \\icmltitle{" + title.replace(": ", ":\\\\") + "}\n" + r"""
  \begin{icmlauthorlist}
    \icmlauthor{Anonymous Authors}{anon}
  \end{icmlauthorlist}
  \icmlaffiliation{anon}{Anonymous Institution}
  \icmlcorrespondingauthor{Anonymous Authors}{anon@example.com}
  \icmlkeywords{Muon, optimizers, memorization, membership inference, privacy, language models}
  \vskip 0.15in
  {\begin{center}
  {\includegraphics[width=\textwidth]{../figs/teaser.pdf}}\vspace{-2mm}
  \captionof{figure}{""" + teaser_cap + r"""}
  \label{fig:teaser}
  \end{center}}
  \vskip 0.1in
]

\printAffiliationsAndNotice{}

\begin{abstract}
""" + abstract + "\n\\end{abstract}\n\n" + widen(fix(body)) + \
    "\\bibliography{../references}\n\\bibliographystyle{icml2026}\n\n\\newpage\n\\appendix\n\\onecolumn\n" + fix(app) + "\\end{document}\n"
open("main.tex", "w").write(out)
print("wrote icml/main.tex")
