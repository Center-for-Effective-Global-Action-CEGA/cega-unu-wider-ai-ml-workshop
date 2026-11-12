# AI & Machine Learning for Economics Research

Materials for the CEGA–UNU-WIDER three-day workshop on AI and machine learning for economics research.

Each session has a Quarto page and a Google Colab notebook under `modules/`.

## Layout

- `index.qmd`: site landing page with the three-day schedule
- `_quarto.yml`: site config (navbar, sidebar, theme)
- `_variables.yml`: GitHub owner/repo used to build the Colab links
- `modules/<session>/index.qmd`: session page with the "Open in Colab" badge
- `modules/<session>/<session>.ipynb`: the Colab notebook
- `.github/workflows/publish.yml`: renders and publishes the site to the `gh-pages` branch

## Colab links

Each badge points to `https://colab.research.google.com/github/<owner>/<repo>/blob/main/modules/<session>/<session>.ipynb`.
Colab can open a notebook from GitHub only if the repo is public (or the viewer has access to it),
so the links will not work for participants while the repo is private.

## Local preview

```bash
quarto preview
```

## Adding a session

1. Create `modules/<slug>/index.qmd` and `modules/<slug>/<slug>.ipynb`.
2. Add the pages to the sidebar in `_quarto.yml` and to the schedule in `index.qmd`.
