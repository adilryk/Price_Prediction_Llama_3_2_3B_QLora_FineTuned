# Product Price Prediction: Llama 3.2 3B + QLoRA

Fine-tunes **`meta-llama/Llama-3.2-3B`** with **QLoRA** (4-bit NF4 quantization + LoRA adapters) to predict a product's price in dollars from its text description. The model runs on a single Colab T4 GPU. Training metrics are tracked in Weights & Biases and the adapter is pushed to the Hugging Face Hub.

## Results

Evaluated on 200 held-out test items:

| Metric | Value |
|---|---|
| Average error | **$67.07** (±13.61) |
| MSE | 14,145 |
| R² | 35.6% |

![Model evaluation: error curve and predicted vs. actual price](image.png)

- **Top plot:** running average error as more test items are scored. It settles at about $67 after roughly 100 items.
- **Bottom plot:** predicted vs. actual price. The dashed line is a perfect prediction. Dots are colored by error size: green is close, orange is moderate, red is large.
- **Pattern:** the model is accurate on low-priced items (most green dots sit near the line). It under-predicts expensive items, which explains the modest R².

## How it works

**Task format.** Each example is a prompt ending in `Price is $`, and the model completes it with the price:

```
What does this cost to the nearest dollar?

Title: ...
Category: ...
Brand: ...
Description: ...
Details: ...

Price is $
```

**Pipeline**

1. Load the 4-bit quantized base model (about 2.2 GB in memory).
2. Attach LoRA adapters (18.4M trainable parameters, 0.57% of 3.23B).
3. Fine-tune with `trl.SFTTrainer`, logging to Weights & Biases.
4. Push the adapter to the Hugging Face Hub.
5. Reload the adapter on the quantized base model and score it on the test split.

## Configuration

| Setting | Value |
|---|---|
| Base model | `meta-llama/Llama-3.2-3B` |
| Dataset | [`ed-donner/items_prompts_lite`](https://huggingface.co/datasets/ed-donner/items_prompts_lite) (20,000 train / 500 val) |
| Quantization | 4-bit NF4, double quantization, fp16 compute |
| LoRA | r = 32, alpha = 64, dropout = 0.1 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Batch size | 8 per device × 4 gradient accumulation = 32 effective |
| Max sequence length | 128 tokens |
| Optimizer | `paged_adamw_32bit` |
| Learning rate | 1e-4, cosine schedule, 20 warmup steps |
| Epochs | 1 |
| Precision | fp16, gradient checkpointing |

## Repository contents

| File | Description |
|---|---|
| `Llama_3_2_3B_QLora.ipynb` | Fine-tuning notebook (setup, training, push to Hub) |
| `Llama_3_2_3B_QLora_FineTuned.ipynb` | Fine-tuning plus evaluation of the trained adapter |
| `image.png` | Evaluation results |

## Run it

1. Open a notebook in [Google Colab](https://colab.research.google.com/) with a GPU runtime (T4 is enough).
2. Add two Colab secrets: `HF_Token` (Hugging Face token with write access and Llama access) and `wandb` (Weights & Biases API key).
3. Set `HF_USER` in the constants cell to your Hugging Face username.
4. Run all cells.

**Requirements:** `bitsandbytes==0.48.2`, `trl==0.25.1`, `transformers==4.57.6`, plus `peft`, `datasets`, `wandb` and `torch`. The first notebook cell installs the pinned packages.

## Acknowledgements

Dataset and the `util.py` evaluation helper come from Ed Donner's [LLM Engineering](https://github.com/ed-donner/llm_engineering) course.
