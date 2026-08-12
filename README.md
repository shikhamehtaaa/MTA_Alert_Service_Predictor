MTA Service Alert Predictor:

Predicts how an MTA service alert will evolve over time. So, given an initial alert, the model generates the likely next update, mimicking how MTA typically revises and follows up on service disruptions.

Overview:

MTA service alerts are often updated multiple times as an incident develops. This project frames that pattern as a sequence-prediction task: given the current alert text and metadata like affected line, status, and hour, predict the next alert update using a few-shot prompted LLM.

Data:

Source: MTA Service Alerts dataset (Beginning April 2020), ~454K raw alert records.
Processing: Alerts are grouped by Event ID and sorted by Update Number to build current alert, next alert pairs, each tagged with status, affected line(s), and hour of day.
Split: 80/20 train/test split on the paired dataset.

Approach:

Few-shot prompting: A fixed set of example (alert, next update) pairs, optionally with metadata context, is prepended to each query to condition the model's generation.

Models compared:

- TinyLlama-1.1B-Chat
- Mistral-7B-Instruct-v0.2

Variants tested per model:

- Baseline — few-shot prompted only
- LoRA fine-tuned — parameter-efficient fine-tuning on the train split
- 4-bit quantized — for memory/latency comparison

Evaluation:

Each model/variant is scored on:

- ROUGE-L and BERTScore (F1) — text similarity between predicted and actual next alert
- Empty output rate — how often generation failed to produce usable text
- Average latency (seconds/prediction)
- Peak GPU memory (MB)
- Results are visualized as latency vs. quality tradeoff plots to identify the best model/variant for deployment constraints.

Tech Stack:

- Python, pandas
- Hugging Face transformers, datasets, peft (LoRA), bitsandbytes (4-bit quantization)
- bert-score, rouge-score for evaluation
- matplotlib, seaborn for visualization
- Google Colab (L4 GPU)

Running the Demo:

The notebook includes an interactive demo cell: enter a row index from the training set, and it prints the baseline TinyLlama prediction alongside the LoRA fine-tuned prediction, compared against the actual next alert.

Future Work:

Expand training data beyond the current sample size for more robust fine-tuning
Test larger context windows to capture longer alert histories per event
Explore structured output (e.g. pred
