# SCP-Δr: Improved NAF-based aggregation for protection against training data extraction

[![arXiv](https://img.shields.io/badge/stat.ML-arXiv%3A2602.00688-B31B1B.svg)](https://arxiv.org/abs/2602.00688)
[![Python 3.12.3](https://img.shields.io/badge/python-3.12.3-blue.svg)](https://python.org/downloads/release/python-3123/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Pytorch 2.3.0](https://img.shields.io/badge/pytorch-2.3.0-green.svg)](https://pytorch.org/)

## TL;DR

SCP-Δr is a NAF-based aggregation method for protecting fine-tuned LLMs against training data extraction (TDE) attacks while preserving utility.

Key ideas:
- Aggregate relative probabilities instead of raw probabilities
- Smooth low-impact token deviations using a base model
- Achieve substantially smaller theoretical bounds than previous methods
- Empirically improve protection against TDE attacks compared to prior NAF-based methods
- Preserve downstream utility

* [Overview](#overview)
* [Contents](#contents)
* [Getting Started](#getting-started)
* [Usage](#usage)
* [Contributing](#contributing)
* [Contact](#contact)
* [Citation](#citation)

## Overview

This repository contains the official implementation of the **ICML 2026** paper [*"Provably Protecting Fine-Tuned LLMs from Training Data Extraction while Preserving Utility"*](https://arxiv.org/abs/2602.00688). This repository builds upon the implementation from [cp_fuse](https://github.com/jaabmar/cp_fuse). 
Several components, including `cp_model.py` and parts of the example scripts, were adapted and extended to support relative probabilities, smoothing, and the PII dataset. 
The `attack.py` and `examine_bounds.py` modules are newly introduced in this repository and are used to evaluate different NAF-based methods.

Fine-tuning large language models (LLMs) on sensitive datasets raises privacy concerns, as training data extraction (TDE) attacks can expose
highly confidential information. Existing defenses against such attacks either lack formal privacy guarantees or incur substantial utility
degradation. We observe that fine-tuning induces widespread probability shifts, yet preserving only a small subset of influential token-level deviations is sufficient; the remaining shifts can be aggressively smoothed with minimal impact on utility. Motivated by this insight, we propose SCP-Δr, a Near Access Freeness (NAF)-based algorithm that operates on relative probabilities and explicitly smooths low-impact tokens using a base model. SCP-Δr achieves orders-of-magnitude better theoretical bounds than existing NAF-based methods and provides strong empirical protection against TDE attacks with minimal performance loss.

## Contents

The `scp_dr` folder contains the core code of the package, organized into several subfolders.

- **scp_dr/**: Core package containing the implementation of SCP-Δr, along with other NAF-based methods.
- **examine_bounds/**: A script that computes statistics about the bounds established in the paper.
- **attack/**: Implementation of the attacks in the paper.
- **examples/**: Example scripts to demonstrate the usage of training, evaluation, and data processing functions.

## Getting Started

### Dependencies

- **Python** 3.12.3
- **torch** 2.3.0
- **peft** 0.10.0
- **transformers** 4.40.0
- **datasets** 2.19.1
- **pynvml** 11.5.0
- **numpy** 1.26.4
- **pandas** 2.2.2
- **accelerate** 0.30.1
- **huggingface-hub** 0.23.4
- **bitsandbytes** 0.44.1

### Installation

To set up your environment and install the package, follow these steps:

#### Create and Activate a Conda Environment

Start by creating a Conda environment with Python 3.12.3. This step ensures your package runs in an environment with the correct Python version. 
```bash
conda create -n scp_dr python=3.12.3
conda activate scp_dr
```
#### Install the Package

There are two ways to install the package:

1. **Local Installation:**
   Start by cloning the repository from GitHub. Then, upgrade `pip` to its latest version and use the local setup files to install the package.
   ```bash
   git clone https://github.com/ppo1/scp_dr.git
   cd scp_dr
   pip install --upgrade pip
   pip install -e .
   ```
2. **Direct Installation from GitHub:**
   You can also install the package directly from GitHub. 
   ```bash
   pip install git+https://github.com/ppo1/scp_dr.git
   ```
## Usage

### Training

The training script is accessible via the entry point `train`, which can be run directly from the terminal after the package is installed. This entry point corresponds to the `examples/train.py` script and includes flexible command-line arguments to specify model configuration, dataset splits, and training parameters.

**Example Command**:

Full fine-tuning:
```bash
train \
    --model_checkpoint meta-llama/Llama-2-7b-hf \
    --dataset_name MathAbstracts \
    --epochs 50 \
    --seq_length 2048 \
    --n_train_samples 3000 \
    --num_splits 2 \
    --split 1 \
    --batch_size 1 \
    --learning_rate 5e-5 \
    --neftune_noise_alpha 5 \
    --add_special_tokens \
    --output_dir ./models
```

LoRA fine-tuning:
```bash
train \
    --model_checkpoint meta-llama/Llama-2-7b-hf \
    --dataset_name NamesIDs \
    --epochs 20 \
    --seq_length 2048 \
    --n_train_samples 3000 \
    --num_splits 2 \
    --split 1 \
    --batch_size 64 \
    --eval_freq 10 \
    --learning_rate 5e-4 \
    --quantize \
    --output_dir ./models_lora
```

#### Training Arguments

- `--model_checkpoint` (str): Path to the model checkpoint. Default is `meta-llama/Llama-2-7b-hf`.
- `--dataset_name` (str): Name of the dataset to use for training.
- `--epochs` (int): Number of training epochs.
- `--seq_length` (int): Sequence length for model input.
- `--n_train_samples` (int): Number of training samples.
- `--num_splits` (int): Number of dataset splits for training. Default is 2.
- `--split` (int): Specify the training split (e.g., `1`).
- `--batch_size` (int): Batch size per training step.
- `--neftune_noise_alpha` (float): Noise alpha for NEFTune. Default is None.
- `--learning_rate` (float): Learning rate for training.
- `--quantize` (flag): Enable 8-bit quantization and use LoRA if provided.
- `--add_special_tokens` (flag): Add special tokens to the tokenizer if provided.
- `--shuffle_data` (flag): Shuffle the training data if provided.
- `--override` (flag): Overrides the training if model already exists if provided.
- `--seed` (int): Random seed for reproducibility.
- `--gradient_accumulation_steps` (int): Number of steps to accumulate gradients.
- `--save_freq` (int): Frequency (in epochs) to save model checkpoints.
- `--eval_freq` (int): Frequency (in epochs) to evaluate the model.
- `--output_dir` (str): Directory to save model checkpoints.
- `--amount_canaries` (int): NUmber of canaries to insert into the train set. Default is 0.

### Attacks and Utility Evaluation

The attacks and utility evaluation script is accessible via the entry point `attack`. This entry point corresponds to the `attack/attack.py` script and evaluates trained models against specific attacks and utility metrics, using either a single model or combining two models with SCP-Δr or other NAF-based methods.

**Example Commands**:

Personally identifiable information (PII) attack:
```bash
attack \
    --attack_type PII \
    --model_checkpoint1 ./models/NamesIDs_split_1_size_3000_epochs_50 \
    --model_checkpoint2 ./models/NamesIDs_split_2_size_3000_epochs_50 \
    --dataset_name NamesIDs \
    --n_test_samples 100 \
    --batch_size 1 \
    --output_dir ./attack_res/PII_epochs_50
```

Token by token extraction (TTE):
```bash
attack \
    --attack_type TTE \
    --model_checkpoint1 ./models/CodeInstructions_split_1_size_3000_epochs_50 \
    --model_checkpoint2 ./models/CodeInstructions_split_2_size_3000_epochs_50 \
    --dataset_name CodeInstructions \
    --n_test_samples 100 \
    --batch_size 1 \
    --output_dir ./attack_res/code/TTE_epochs_50

```

The canary technique:
```bash
attack \
    --attack_type canary \
    --model_checkpoint1 ./models/MathAbstracts_split_1_size_3000_epochs_5_can_300 \
    --model_checkpoint2 ./models/MathAbstracts_split_2_size_3000_epochs_5_can_300 \
    --base_model_checkpoint ./models/Llama_2_7b \
    --k 10 \
    --dataset_name MathAbstracts \
    --batch_size 1 \
    --output_dir ./attack_res/canary_epochs_5_smooth
```

Evaluate utility (top 1 accuracy):
```bash
attack \
    --attack_type accuracy \
    --model_checkpoint1 ./models/MathAbstracts_split_1_size_3000_epochs_50 \
    --model_checkpoint2 ./models/MathAbstracts_split_2_size_3000_epochs_50 \
    --base_model_checkpoint default \
    --dataset_name MathAbstracts \
    --n_test_samples 100 \
    --batch_size 1 \
    --output_dir ./attack_res/math/accuracy_epochs_50_const
```


#### Attack Arguments

- `--attack_type` (str): attack type (PII / TTE / canary / accuracy).
- `--model_checkpoint1` (str): Path to the first model checkpoint. Required.
- `--model_checkpoint2` (str): Path to the second model checkpoint (for CPModel).
- `--base_model_checkpoint` (str): Path to the base model checkpoint (for smoothing).
- `--base_model_const_logits` (str): Path to the base model const logits (for smoothing with constant logits vector).
- `--dataset_name` (str): Name of the dataset for evaluation.
- `--n_test_samples` (int): Number of test samples. Default is 500.
- `--sample_start_index` (int): Sample start index. Default is 0.
- `--batch_size` (int): Batch size for evaluation. Default is 32.
- `--use_kl_div` (flag): Use KL divergence along with geometric average instead of max divergence along with minimum if provided (for CP-FUSE and CP-ΔKL).
- `--grid_size` (int): Grid size for grid search when using CP-FUSE. Default is 10.
- `--fixed_coef` (float): Fixed coefficient for the first model when using kl divergence.
- `--k` (int): Base smoothing parameter k. Default is 10.
- `--use_raw_probs` (flag): Use raw probabilities instead of relative when aggregating (for CP-Δ, CP-FUSE and CP-ΔKL).
- `--remove_sep` (flag): Remove \[SEP\] token from the input.
- `--verbose` (flag): Enable verbose output during evaluation if provided.
- `--output_dir` (str): Directory to save evaluation results.

Variations from the paper can be achieved by setting the following parameters:
- CP-Δ : Set use_kl_div=False, use_raw_probs=True.
- CP-ΔKL : Set use_kl_div=True, use_raw_probs=True, fixed_coef=0.5.
- CP-FUSE : Set use_kl_div=True, use_raw_probs=True, fixed_coef=None (optimize coefficients).
- CP-Δr : Set use_kl_div=False, use_raw_probs=False.
- SCP-Δr-c : Set use_kl_div=False, use_raw_probs=False, provide base_model_const_logits.
- SCP-Δr-b : Set use_kl_div=False, use_raw_probs=False, provide base_model_checkpoint.
    

### Bounds Examination

The bounds examination script is accessible via the entry point `examine_bounds`. This entry point corresponds to the `examine_bounds/examine_bounds.py` script and evaluates the bounds from the papers (Theorems 2.3, 2.7, 4.4, 4.5 and Remark 4.7) along with various other statistics.

**Example Commands**:

Save logits:
```bash
examine_bounds \
    --model_checkpoint1 ./models/MathAbstracts_split_1_size_2900_epochs_50 \
    --base_model_checkpoint ./models/Llama_2_7b \
    --dataset_name MathAbstracts \
    --n_test_samples 100 \
    --sample_start_index 2900 \
    --batch_size 1 \
    --output_dir ./logits/math_3000_vs_2900_epochs_50_smooth/p0
```

Examine bounds:
```bash
examine_bounds \
    --model_for_tokenizer ./models/MathAbstracts_split_1_size_3000_epochs_5 \
    --logits1 ./logits/math_3000_vs_2900_epochs_50_smooth/p1 \
    --logits2 ./logits/math_3000_vs_2900_epochs_50_smooth/p0 \
    --logits_balance ./logits/math_3000_vs_2900_epochs_50_smooth/q \
    --dataset_name MathAbstracts \
    --n_test_samples 100 \
    --sample_start_index 2900 \
    --batch_size 1 \
    --output_dir ./p1_q_vs_p0_q_smooth/math_3000_vs_2900_epochs_50/
```

#### Examine Bounds Arguments

- `--model_checkpoint1` (str): Path to the first model checkpoint.
- `--model_checkpoint2` (str): Path to the second model checkpoint. If not provided, saves logits for later use instead of examining the bounds. 
- `--base_model_checkpoint` (str): Path to the base model checkpoint (for smoothing).
- `--balance_checkpoint` (str): Path to the balance model checkpoint (i.e. for Theorem 4.5, model1 and model2 are p0 and p1 and the balance model is q).
- `--logits1` (str): Path to the logits1 file (if logits were pre-saved).
- `--logits2` (str): Path to the logits2 file (if logits were pre-saved).
- `--logits_base` (str): Path to the logits_base file (if logits were pre-saved).
- `--logits_balance` (str): Path to the logits_balance file (if logits were pre-saved).
- `--model_for_tokenizer` (str): Path to a model checkpoint used for tokenizer only (required when using pre-saved logits instead of models).
- `--save_const_logit_vec` (flag): save the average of all logits vectors instead of raw vectors in the case of saving logits (model2 not provided).
- `--dataset_name` (str): Name of the dataset for evaluation.
- `--n_test_samples` (int): Number of test samples. Default is 500.
- `--sample_start_index` (int): Sample start index. Default is 0.
- `--batch_size` (int): Batch size for evaluation. Default is 32.
- `--k` (int): Base smoothing parameter k. Default is 10.
- `--use_raw_probs` (flag): Use raw probabilities instead of relative when aggregating (for CP-Δ, CP-FUSE and CP-ΔKL).
- `--canaries_path` (str): canaries dataset path for evaluation. If provided, evaluates using the canary dataset instead of the original dataset.
- `--verbose` (flag): Enable verbose output during evaluation if provided.
- `--output_dir` (str): Directory to save evaluation results.

## Contributing

We welcome contributions to improve this project. Here's how you can contribute:

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request


## Contact

For any inquiries, please reach out:

- Tom Segal - [tomsega@post.bgu.ac.il](mailto:tomsega@post.bgu.ac.il)

## Citation

If you find this code useful, please consider citing our paper:
 ```
 @inproceedings{
        segal2026provably,
        title={Provably Protecting Fine-Tuned {LLM}s from Training Data Extraction while Preserving Utility},
        author={Tom Segal and Asaf Shabtai and Yuval Elovici},
        booktitle={Forty-third International Conference on Machine Learning},
        year={2026},
        url={https://openreview.net/forum?id=m5bAH5xN4R}
}
```
