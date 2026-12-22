# Experiments

Each experiment has its own folder with the code that turns run logs into report assets and the
report itself:

    experiments/<slug>/
      code/make_report_assets.py   reads the run logs and writes every number, table and figure
      report/main.tex              the report (IEEEtran conference class)
      report/main.pdf              the built report
      report/refs.bib
      report/numbers.tex           generated macros for the numbers used in the text
      report/figures/              generated figures
      report/tables/               generated tables

No number in a report is typed by hand. Run logs are not committed; they are fetched from the
Modal volume into `_local/`. `make report` regenerates the assets (the script prints a SHA-256 of
its output) and builds the PDF with `latexmk`.

`first-gpu-runs/` holds the first measurements on Modal GPUs.
