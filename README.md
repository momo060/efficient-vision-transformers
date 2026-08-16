# Efficient Vision Transformers with Performer Attention and Relative Positional Encoding

This project studies the efficiency and classification performance of Vision Transformers under different attention mechanisms and positional encoding methods. It compares a standard Vision Transformer (ViT) with Performer-based models using absolute positional encoding, Rotary Position Embedding (RoPE), and Separable Translationally Invariant Position Encoding (STRING).

Experiments were conducted on CIFAR-10, CIFAR-100, MNIST, and Fashion-MNIST. The models were evaluated using classification accuracy, training time, and inference time under different sequence lengths, random-feature dimensions, and kernel mappings.

## Highlights

- Implemented a standard Vision Transformer baseline in PyTorch.
- Implemented Performer attention with softmax and ReLU feature maps.
- Extended Performer with RoPE and STRING positional encodings.
- Compared short and long token sequences using patch sizes of 4 and 1.
- Evaluated the effect of using 16, 32, 64, and 256 random features.
- Benchmarked training and inference performance on both GPU and CPU.

## Main Findings

- With patch size 4, the relatively short token sequences did not allow Performer to consistently outperform standard ViT in runtime.
- With patch size 1, Performer required less than half of the training time of standard ViT in the reported experiments.
- ReLU-based feature mappings were generally faster than the softmax approximation.
- RoPE and STRING improved accuracy in several long-sequence experiments, particularly when used with the ReLU feature map.
- Reducing the number of random features substantially improved CPU runtime without producing a clear accuracy decrease on these datasets.

For complete experimental settings, tables, and discussion, see [`report_final.pdf`](report_final.pdf).

## Project Structure

```text
.
├── README.md
├── report_final.pdf
└── code_and_results/
    ├── script/
    │   ├── load_data.py
    │   ├── vit_newest.py
    │   ├── performer_newest.py
    │   ├── performer_withrope.py
    │   └── STRING.py
    ├── final_results/
    │   ├── cal3.py
    │   └── *.txt
    └── cpu_resluts/
        └── *.txt
```

## Requirements

- Python 3.10 or later
- PyTorch
- Torchvision

Install the required packages with:

```bash
python -m pip install torch torchvision
```

For GPU training, install the PyTorch build appropriate for your CUDA environment by following the official PyTorch installation instructions.

## Running the Experiments

The scripts download the selected datasets automatically into a local `data/` directory.

Run the commands from the script directory so that the local `load_data` module can be imported correctly:

```bash
cd code_and_results/script
```

### Standard Vision Transformer

```bash
python vit_newest.py
```

### Performer

```bash
python performer_newest.py
```

### Performer with RoPE

```bash
python performer_withrope.py
```

### Performer with STRING

```bash
python STRING.py
```

The current experiment configurations, including datasets, patch size, feature-map settings, and number of epochs, are defined near the bottom of each script. Generated logs are written to model-specific result directories.

## Experimental Setup

The main experiments use the following settings unless otherwise noted:

| Parameter | Value |
|---|---|
| Datasets | CIFAR-10, CIFAR-100, MNIST, Fashion-MNIST |
| Batch size | 64 |
| Embedding dimension | 128 |
| Encoder depth | 4 |
| Attention heads | 4 |
| MLP dimension | 256 |
| Learning rate | 1e-3 |
| Patch size | 1 or 4 |
| Random features | 16, 32, 64, or 256 |
| Main training run | 30 epochs |

The full report includes the hardware configuration and detailed results for every model variant.

## Selected Results

For long sequences created with patch size 1 and 32 random features, the reported average training times across the four datasets were approximately:

| Model | Average training time per epoch |
|---|---:|
| Standard ViT | 58.16 s |
| Softmax Performer | 28.28 s |
| ReLU Performer with projection | 23.06 s |
| ReLU Performer without projection | 22.18 s |

These results show the runtime advantage of linear attention as sequence length increases. Accuracy and positional-encoding comparisons are available in the report and raw result files.

## Reproducibility Notes

- A fixed seed is used in the Performer-based implementations.
- Dataset downloads and other generated files should not be committed to the repository.
- Runtime results depend on the PyTorch version, hardware, and accelerator configuration.
- The raw text logs included in `code_and_results/final_results/` contain the measurements used in the report.

## Future Improvements

- Add command-line arguments or configuration files for experiment settings.
- Refactor shared model and training code into reusable modules.
- Export experiment summaries to CSV and add result visualizations.
- Add automated tests for model output shapes and attention components.

## Author

Ming Shi

This project was completed as an individual research and implementation project.
