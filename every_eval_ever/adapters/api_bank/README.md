# API-Bank Adapter

Converts official **API-Bank** benchmark results from the pinned EMNLP 2023 arXiv paper HTML ([arXiv:2304.08244v2](https://arxiv.org/abs/2304.08244v2), Alibaba DAMO Academy) into Every Eval Ever (EEE) aggregate records under `data/api-bank/`.

## Source Coverage
- **Table 3**: Main results across **6 models** (`Alpaca-7B`, `ChatGLM-6B`, `GPT-3 Davinci`, `GPT-3.5-turbo`, `GPT-4`, `Lynx-7B`), covering 3 evaluation levels (`call`, `retrieve_call`, `plan_retrieve_call`) and `total` (314 dialogues), with 2 metrics per level: **Correctness** (`%`, `[0, 100]`) and **ROUGE-L** (`[0, 1]`).
- `evaluator_relationship` is `first_party` for the authors' fine-tuned `Lynx-7B` model and `third_party` for the 5 baseline models.
- **Aggregate-only (`documentation`)**: The paper and upstream repository do not publish model execution transcripts, so no `_samples.jsonl` sidecars are emitted.

## Usage

```bash
uv run python -m every_eval_ever.adapters.api_bank.adapter \
  --output-dir /tmp/eee-api-bank/data/api-bank
```

Offline replay from a saved copy of the paper HTML:

```bash
uv run python -m every_eval_ever.adapters.api_bank.adapter \
  --input-html /path/to/2304.08244v2.html \
  --no-registry-resolve \
  --output-dir /tmp/eee-api-bank/data/api-bank
```

## Notes
- All 6 evaluated models resolve against `eval-card-registry` (`openai/davinci-001`, `openai/gpt-3.5-turbo-0613`, `openai/gpt-4-0613`, `tatsu-lab/alpaca-7b-wdiff`, `zai-org/chatglm-6b`, `liminghao1630/Lynx-7b`).
- Table 7 (Section 7.4 Call-only fine-tuning ablation vs ToolAlpaca) is intentionally out of scope.
- Dialogue counts (`214 / 50 / 50 / 314`) are stored in `source_data.additional_details.num_dialogues` rather than `uncertainty.num_samples`, since Correctness is computed over API calls and ROUGE-L over response turns.
- Within each log, the two metrics on a level share `evaluation_name` (`api-bank.<slug>`) and are distinguished by `metric_config.metric_id` (`accuracy` vs `rouge-l`), matching the repo convention for multi-metric benchmarks.
- Registered in `every_eval_ever/adapters/catalog.py` with `runnable=False` (static paper table).
