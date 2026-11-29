# Thesis: Local LLM-Based Natural Language Interface for Autonomous FPV Drones

LaTeX template for the thesis, structured according to the guidelines at
<https://www.christianbaun.de/hilfe_abschlussarbeit.html#Inhalt>.

## Status (2026-11-18)

Updated from the project's findings up to stack `drone_agent` 0.38.0 and
the end-to-end evaluation of 17-18 November 2026 (23 flights from words).

- Chapter 5 is restructured: Section 5.4 reports the development flights
  (series A-J) as measured at the time; Section 5.5 is the end-to-end
  evaluation (series K), computed from the 23 flight logs by script.
- Three data figures were generated from those logs: `figures/e2e_outcomes.pdf`,
  `figures/approach_range_vs_tape.pdf`, `figures/approach_lateral_gap.pdf`.
- Chapters 1, 3, 4 and 6, both abstracts and the appendix are updated to
  stack 0.38 (seven skills, ordering rules in the validator, drift measured
  from the commanded path). Chapter 2 has a new section on LLM interfaces for
  drones; its five new references were checked against their arXiv records,
  except Baig et al., whose author list must be completed from the PDF.
- Stack 0.38.0 is 0.37.0, the version the 23 flights were flown with,
  plus the three stack corrections and nothing else. Replayed through both:
  0.37.0 reproduces 43 of the 44 recorded skill outcomes; 0.38.0 matches
  0.37.0 on all but the 22:46 approach, which it no longer aborts. The
  offline suite has 294 checks.
- The aircraft and the build are now in the thesis (added 2026-11-18):
  Section 4.1 describes both cinewhoops (2.2-inch with the MTF-01P; 3.5-inch
  with the forward MT-15), why ArduPilot was chosen, how vibration was
  treated in the build, and the harmonic notch tuning. Section 3.2 explains
  why the aircraft carries no companion computer and compares that with a
  companion-computer drone (photos, a diagram and a table). Chapter 2, the
  contributions in Chapter 1, both abstracts and the summary in Chapter 6
  point to it. FLUC's row in Table 2.1 was corrected: its paper reports
  simulation only. Lim et al.'s row now says their quadcopter carries a
  Jetson Orin Nano while the models run on a ground workstation.
- Photo placeholders: copy a picture into `figures/` under the name below
  (`.jpg`, `.png` or `.pdf`) and run `make`; nothing in the chapters has to
  change. Until then a red frame says what belongs there. `make` notices a
  new file in `figures/` and forces a full rebuild; with another tool
  (Overleaf, TeXstudio, `make watch`) use its "recompile from scratch" once.

  | File name                  | Shows                                          | Used in          |
  |----------------------------|------------------------------------------------|------------------|
  | `figures/airframe_22in`    | the 2.2-inch aircraft, flow sensor visible     | Fig. 3.1b, 4.1a  |
  | `figures/airframe_35in`    | the 3.5-inch aircraft with the forward MT-15   | Fig. 4.1b        |
  | `figures/companion_drone`  | a drone with a companion computer and sensors  | Fig. 3.1a        |
  | `figures/notch_22in`       | gyro spectrum before and after the notch       | Fig. 4.2         |

- Facts only you know are marked `\TODO` in Section 4.1: parts of both
  aircraft (Table 4.2), the notch parameters (Table 4.3), how the flight
  controller, wiring and flow sensor are mounted, whether the 3.5-inch was
  tuned the same way, and AutoTune or manual tuning. Section 3.2 also asks you
  to confirm the details of your earlier companion-computer prototype.
- Open points are marked `\TODO{...}` and print in red. List them with
  `grep -rn 'TODO{' chapters backmatter frontmatter`.
- `code/system_prompt_0.38.0.txt` is the planner's prompt of version 0.38;
  Appendix B prints it. `code/system_prompt_0.17.0.txt` is kept for history.
- The architecture figure is drawn with TikZ in `chapters/03_design.tex`.

## Building

```sh
make              # full build (latexmk: pdflatex + bibtex, repeated to convergence)
make watch        # rebuild automatically on every save
make clean        # remove auxiliary files, keep main.pdf
make distclean    # remove auxiliary files and main.pdf
```

To compile a **single chapter** while keeping correct page numbers and
cross-references, use `\includeonly`:

```sh
make chapter CH=chapters/04_implementation    # produces draft.pdf
```

Alternatively, uncomment the `\includeonly{...}` line in `main.tex`.

> The bibliography uses `biblatex` with the **bibtex** backend, because this
> machine has `bibtex` but not `biber` installed. If you install `biber`
> later, change `backend=bibtex` to `backend=biber` in
> `latex-style/preamble.tex` and `$bibtex_use` handling in `latexmkrc`.

## Files

| Path | Contents |
| --- | --- |
| `main.tex` | Master document; document class options and the order of all parts |
| `latex-style/preamble.tex` | Packages, page layout, listing style, **thesis metadata** |
| `latex-style/acronyms.tex` | Abbreviation definitions (`\DeclareAcronym`, preamble-only) |
| `frontmatter/` | Title page, declaration, acknowledgments, abstracts, abbreviation list |
| `chapters/` | The six body chapters |
| `backmatter/appendix.tex` | Appendices (long code, corpus, measurement data, configs) |
| `bibliography/references.bib` | Bibliography database |
| `figures/` | Figures — prefer vector formats (PDF/EPS) over screenshots |

## First steps

1. Open `latex-style/preamble.tex` and edit the metadata block at the bottom:
   university, faculty, degree programme, thesis type, matriculation number,
   supervisors, and city. Everything else picks those values up automatically.
2. Check your examination regulations for the exact required wording of the
   *Eidesstattliche Erklärung* in `frontmatter/declaration.tex`, and whether a
   German *Kurzfassung* is required alongside the English abstract.
3. Replace the placeholder text in the chapters. Every heading is followed by
   a hint describing what belongs there.

## Structure (per the guideline)

Title page → Eidesstattliche Erklärung → Acknowledgments → Kurzfassung →
Abstract → Table of Contents → List of Figures → List of Tables → List of
Listings → List of Abbreviations → Introduction → State of the Art → Design →
Implementation → Evaluation → Conclusion and Outlook → Appendices →
Bibliography.

## Formatting conventions already configured

- Serif body font (Latin Modern), justified text, 1.5 line spacing, 12 pt.
- A4, double-sided (`twoside`), chapters start on right-hand pages
  (`openright`), inner margin 3.5 cm plus binding offset for annotation space.
  For a screen-only version, change `twoside` to `oneside` in `main.tex`.
- Roman page numbers in the front matter, Arabic from Chapter 1 onwards.
- Orphan and widow lines suppressed (`\clubpenalty`/`\widowpenalty`).
- Figures, tables, and listings are numbered, captioned, and referenced with
  `\Cref{...}`; captions carry a source note.
- Citations are numeric (`[1]`) via `biblatex`; cite with `\cite{key}`.

## Writing reminders from the guideline

- Target length: Bachelor 50–80 pages, Master 80–140 pages (not binding).
- Every figure, table, and listing must be referenced from the running text
  and must state its source in the caption.
- Never place two headings directly after one another — always write at least
  a short paragraph of text under each heading.
- Report failures and negative results in the evaluation; they belong there.
- Long source code belongs in the appendix, not in the body chapters.
- For web sources, always record the access date (`urldate` in the `.bib`).
