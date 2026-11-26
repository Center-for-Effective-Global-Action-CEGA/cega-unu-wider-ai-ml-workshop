# AI & Machine Learning for Economics Research

Materials for the CEGA–UNU-WIDER three-day workshop on AI and machine learning for economics research.

Each session has a Quarto page and a Google Colab notebook under `modules/`.

## Layout

- `index.qmd`: site landing page with the three-day schedule
- `_quarto.yml`: site config (navbar, sidebar, theme)
- `_variables.yml`: GitHub owner/repo used to build the Colab links
- `requirements.txt`: packages for running the notebooks locally
- `modules/<session>/index.qmd`: session page with the "Open in Colab" badge
- `modules/<session>/<session>.ipynb`: the Colab notebook
- `.github/workflows/publish.yml`: renders and publishes the site to the `gh-pages` branch

## Colab links

Each badge points to `https://colab.research.google.com/github/<owner>/<repo>/blob/main/modules/<session>/<session>.ipynb`.
Colab can open a notebook from GitHub only if the repo is public (or the viewer has access to it),
so the links will not work for participants while the repo is private.

## Running the notebooks

**Google Colab:** nothing to install. The notebooks only use packages Colab already includes.

**Locally (Positron, VS Code, Jupyter):** create the project environment once, from the repo root:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Without `uv`: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
Then select the `.venv` interpreter in your editor. Notebooks that need extra packages
will list them in `requirements.txt`.

## Local preview

```bash
quarto preview
```

## Adding a session

1. Create `modules/<slug>/index.qmd` and `modules/<slug>/<slug>.ipynb`.
2. Add the pages to the sidebar in `_quarto.yml` and to the schedule in `index.qmd`.
