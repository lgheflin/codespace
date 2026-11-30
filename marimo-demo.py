import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import altair as alt
    import pandas as pd
    import umap
    from datasets import load_dataset

    return alt, load_dataset, pd, umap


@app.cell
def _(load_dataset, pd):
    # Embeddings (CLIP) and the matching test images
    emb = pd.read_csv(
        "https://raw.githubusercontent.com/UNC-BIOS-512/jupyterlite/main/data/bloodmnist-emb.csv.gz"
    )
    images = load_dataset("danjacobellis/bloodmnist_224", split="test")
    cell_types = [
        "basophil",
        "eosinophil",
        "erythroblast",
        "immature granulocyte",
        "lymphocyte",
        "monocyte",
        "neutrophil",
        "platelet",
    ]
    assert len(emb) == len(images)
    assert emb["label"].tolist() == [x[0] for x in images["label"]]
    return cell_types, emb, images


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Steps
    1. Make a UMAP of the embeddings
    2. Select points in the UMAP and visualize the images
    """)
    return


@app.cell
def _(cell_types, emb, pd, umap):
    _embedding_cols = [f"dim_{i}" for i in range(1, 513)]
    _reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    _coords = _reducer.fit_transform(emb[_embedding_cols].to_numpy())

    umap_df = pd.DataFrame(
        {
            "umap_1": _coords[:, 0],
            "umap_2": _coords[:, 1],
            "cell_type": emb["label"].map(dict(enumerate(cell_types))),
        }
    )
    umap_df.head()

    return (umap_df,)


@app.cell
def _(alt, mo, umap_df):
    umap_chart = (
        alt.Chart(umap_df)
        .mark_point(size=10, opacity=0.6, filled=True)
        .encode(
            x=alt.X("umap_1:Q", title="UMAP 1"),
            y=alt.Y("umap_2:Q", title="UMAP 2"),
            color=alt.Color("cell_type:N", title="Cell type"),
            tooltip=["cell_type:N"],
        )
        .properties(width=500, height=400, title="UMAP of CLIP embeddings")
    )

    umap_select = mo.ui.altair_chart(umap_chart, chart_selection="interval")
    umap_select

    return (umap_select,)


@app.cell
def _(images, mo, umap_select):
    _selected = umap_select.value
    _max_tiles = 40

    if _selected.empty:
        _grid = mo.md(
            "*Drag a rectangle over the UMAP to preview the selected cells' images.*"
        )
    else:
        _rows = list(_selected.itertuples())[:_max_tiles]
        _tiles = [
            mo.image(
                images[_r.Index]["image"],
                width=90,
                height=90,
                rounded=True,
                caption=_r.cell_type,
            )
            for _r in _rows
        ]
        _grid = mo.vstack(
            [
                mo.md(f"**{len(_selected)}** cells selected — showing {len(_rows)}"),
                mo.hstack(_tiles, wrap=True, gap=0.4, align="center"),
            ],
            gap=0.5,
        )

    _grid

    return


if __name__ == "__main__":
    app.run()
