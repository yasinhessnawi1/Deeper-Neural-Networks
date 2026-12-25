<div align="center">

<p>
<picture>
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/wordmark-dark.svg">
  <img src="assets/readme/wordmark-light.svg" width="560" alt="Deeper Neural Networks">
</picture>
</p>

**Ten small studies in deep learning, from loss functions to research agents.<br>Each one has its code and a short report.**

<img src="generative-ai/comparison_all_models.png" width="720" alt="Four rows of small clothing images: from a denoising autoencoder, a variational autoencoder, a GAN and a diffusion model.">

<sub>Clothes drawn by four kinds of generative model trained on Fashion-MNIST. From the top: denoising autoencoder, variational autoencoder, GAN and diffusion.</sub>

</div>

These are the assignments of a master's course on deep neural networks at the University of Agder, spring 2026. Most models are small and trained from scratch, so that the effect of one idea at a time is visible.

## The ten studies

| Study | What was tested | What came out |
| --- | --- | --- |
| [Depth, architecture and loss](depth-architecture-loss-functions) | Shallow and deep networks, four losses, focal loss | Twelve plain layers did worse than three (91.1 against 92.6 per cent on Fashion-MNIST). Skip connections with batch normalisation turned that into 93.2. |
| [Attention and transformers](attention-transformers) | Self-attention by hand, T5-small tuned on 24 questions about films | 5 of 10 answers right. It often answered "Christian Bale" when unsure. |
| [Modern architectures](modern-architectures) | ResNet, Inception and SqueezeNet blocks on CIFAR-10, YOLOv8n against RT-DETR-L | A mix of the three blocks reached 86.7 per cent with 60 per cent fewer parameters than the best model at 88.7. |
| [Embeddings and experts](embeddings-moe) | Autoencoder, contrastive and CLIP embeddings, a mixture of experts | 16 numbers per image, learned on Fashion-MNIST itself, did slightly better there than CLIP's 512 (86.1 against 85.1 per cent). |
| [Explainable AI](explainable-ai) | Occlusion, Grad-CAM, LIME and SHAP on one model | On wrong answers the model often looks at the background. |
| [Generative AI](generative-ai) | Denoising autoencoder, variational autoencoder, GAN, diffusion | The GAN drew the sharpest new images, with signs of repeating itself. |
| [Graphs and state spaces](gnn-ssm) | A graph network, Mamba and both combined on product names | All reached 99.5 per cent. Mamba trained 7.5 times faster than the graph network. |
| [Images and text as a graph](multimodal-gnn) | Three ways to combine two kinds of data, learning with few labels | Combining early was best, 98.1 per cent. |
| [Course chatbot](rag-chatbot) | Retrieval over 72 course pages from the university's website | A multilingual embedding model mattered more than any other change. |
| [Research agents](agentic-systems) | One agent, parallel searches, and a planner with workers | Parallel search took half the time of one agent, with a report of similar length. |

## Two results in pictures

### A mixture of experts

<p>
<picture>
  <source media="(max-width:640px) and (prefers-color-scheme:dark)" srcset="assets/readme/moe-phone-dark.svg">
  <source media="(max-width:640px) and (prefers-color-scheme:light)" srcset="assets/readme/moe-phone-light.svg">
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/moe-dark.svg">
  <img src="assets/readme/moe-light.svg" width="100%" alt="CIFAR-10 test accuracy. Mixture of the four 89.3 per cent, ResNet-like 88.5, SuperNet 86.8, Inception-like 85.2, SqueezeNet-like 75.3.">
</picture>
</p>

The router gave about 71 per cent of its trust to the ResNet and 27 to the hybrid, whatever the picture showed. The gain over the best single model is small, under one percentage point.

### Where a network looks

<img src="explainable-ai/gradcam_correct.png" width="380" alt="Grad-CAM heat maps over five small photos. The warm areas lie on the cat, the ships, the aeroplane and the frog.">

<sub>Grad-CAM on five CIFAR-10 images the model got right. Warm colours mark what counted most for the answer.</sub>

## Run it

```bash
pip install -r requirements.txt
python depth-architecture-loss-functions/run_all.py
python generative-ai/part_a_denoising_ae.py
```

Every script runs from the root of the repository, and most download their data on first use. Several folders have a README with the order to run things in.

- The Mamba model needs an NVIDIA GPU.
- The product data comes from Kaggle through `gnn-ssm/download_data.py`.
- The chatbot and the research agents call a language model through OpenRouter. Set your own key in `OPENROUTER_API_KEY`.

## Limits

The numbers are single runs from the reports, without repeated seeds, so differences of a point or less may be chance.
