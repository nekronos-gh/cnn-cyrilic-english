import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import cv2
    import torch
    import sklearn
    import marimo as mo

    mo.md(
        f"""
        **OpenCV:** {cv2.__version__}

        **PyTorch:** {torch.__version__}

        **Scikit-learn:** {sklearn.__version__}

        **CUDA available:** {torch.cuda.is_available()}
        """
    )
    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    Hello!!!
    """)
    return


if __name__ == "__main__":
    app.run()
