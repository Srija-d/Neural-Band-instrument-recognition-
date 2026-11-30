---
title: Neural Band Instrument Recognition
emoji: 🎻
colorFrom: indigo
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Identify the instrument in a music clip (IRMAS, 11 classes)
---

# Neural Band: instrument recognition demo

Upload or record a clip and see which of the 11 IRMAS instruments the models hear.

Models: AST zero-shot, PANNs zero-shot, and the project's CNN trained on IRMAS
(enabled when `checkpoints/cnn/*.pt` is present).

Code: https://github.com/Srija-d/Neural-Band-instrument-recognition-
