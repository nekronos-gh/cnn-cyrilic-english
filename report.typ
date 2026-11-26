#set page(
  paper: "a4",
  margin: (x: 2cm, y: 1.8cm),
  numbering: "1",
)
#set text(font: "Libertinus Serif", size: 10pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.")
#show heading.where(level: 1): set text(size: 17pt, weight: "bold")
#show heading.where(level: 2): set text(size: 13pt, weight: "bold")

= Evaluation report

This report compares the English and Bulgarian convolutional neural networks trained by this project. Both models use the same CNN architecture and were trained for five epochs. Evaluation uses the held-out test splits: 14,800 English examples across the configured 26-letter alphabet and 8,645 Bulgarian examples across 30 letters. The results and figures below are generated from the saved evaluation outputs in `results/`.

== Summary of recognition results

#table(
  columns: (2.1fr, 1fr, 1fr),
  align: (left, right, right),
  [*Metric*], [*English*], [*Bulgarian*],
  [Test samples], [14,800], [8,645],
  [Test classes represented], [19 / 26], [30 / 30],
  [Top-1 accuracy], [90.86%], [96.02%],
  [Top-3 accuracy], [98.70%], [99.33%],
  [Test loss], [0.2695], [0.1263],
  [Balanced accuracy], [91.05%], [95.87%],
  [Model parameters], [227,098], [227,614],
)

The Bulgarian network has the stronger test scores in this evaluation: its top-1 accuracy is 5.16 percentage points higher, and its test loss is lower by 0.1433. Its balanced accuracy is also higher, indicating stronger recognition across the represented test classes. The English test split represents 19 of its 26 output classes, while the Bulgarian split represents all 30 classes; the English test scores therefore do not assess seven output classes. 

== Training curves

The plots show training and validation accuracy and loss by epoch. The English validation accuracy peaks at about 92.26% and ends at 92.13%; the Bulgarian validation accuracy ends at 96.27%. Training loss falls in both runs. The English validation loss reaches its minimum before the final epoch and rises
slightly at the end, while Bulgarian validation loss continues to improve slightly through the final epoch. This suggests mild late-epoch overfitting in the English run, but not a large divergence between its training and validation curves.

#grid(
  columns: (1fr, 1fr),
  gutter: 10pt,
  figure(
    image("results/english/accuracy.png", width: 100%),
    caption: [English training and validation accuracy],
  ),
  figure(
    image("results/bulgarian/accuracy.png", width: 100%),
    caption: [Bulgarian training and validation accuracy],
  ),
)

#grid(
  columns: (1fr, 1fr),
  gutter: 10pt,
  figure(
    image("results/english/loss.png", width: 100%),
    caption: [English training and validation loss],
  ),
  figure(
    image("results/bulgarian/loss.png", width: 100%),
    caption: [Bulgarian training and validation loss],
  ),
)

== Recognition errors

The normalized confusion matrices show the fraction of each actual class predicted as each output class; the diagonal represents correct recognition. The English network's largest confusions are `I` as `L` (218 examples), `L` as `I` (138), and `G` as `Q` (134). For Bulgarian, the largest is `Й` as `И` (21),
followed by `А` as `Л` (13) and `И` as `Й` (12). These pairs have similar handwritten forms, so stroke shape and writing style can make them difficult to distinguish.

#grid(
  columns: (1fr, 1fr),
  gutter: 10pt,
  figure(
    image("results/english/confusion_matrix_normalized.png", width: 100%),
    caption: [English normalized confusion matrix],
  ),
  figure(
    image("results/bulgarian/confusion_matrix_normalized.png", width: 100%),
    caption: [Bulgarian normalized confusion matrix],
  ),
)

The English official test split does not contain `T`, `U`, `V`, `W`, `X`, `Y`, or `Z`. This is a test-set coverage limitation, not evidence that the model misreads these classes.

== Conclusion

On the provided held-out sets, both models recognize most handwritten letters
correctly, with stronger measured performance from the Bulgarian model. Training and validation curves show convergence over five epochs. The small late increase in English validation loss suggests mild overfitting, while the Bulgarian validation loss continues to improve; overall, neither model shows a large gap between training and validation performance. Confusions are concentrated among visually similar characters, and the English test-set coverage gap limits assessment of its unrepresented output classes.
