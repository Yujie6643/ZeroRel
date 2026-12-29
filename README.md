# ZeroRel-v1 

Use existing checkpoints to compute ROC AUC on 12 binary classification tasks across 7 RelBench datasets or to export predictions for individual queries.

**This repository provides inference and evaluation code only.** Each mode (`stage1`, `stage2`, or `final`) selects a single checkpoint and its corresponding inference configuration. All three modes run independently. The program loads only the parameters required for inference and keeps them frozen. To evaluate the final model, run `final` directly.

| Mode | How the checkpoint was trained | Default checkpoint path |
| --- | --- | --- |
| `stage1` | Stage 1 alignment of the GNN and LLM | `cache/align_checkpoints/<key>/<key>_align.pt` |
| `stage2` | Standalone progressive cell reconstruction without Stage 1 initialization | `cache/cell_checkpoints/<key>/<key>_cell.pt` |
| `final` | Progressive cell reconstruction initialized from the Stage 1 checkpoint | `cache/aligned_cell_checkpoints/<key>/<key>_cell.pt` |

## Quick Start

On Linux x86_64 with Python 3.10, open a terminal in the project directory. The dependencies match the original experimental environment, including the CUDA 11.8 build of PyTorch 2.1.2 and the corresponding PyG extensions. If your environment already matches these versions, you can skip installation.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `ZEROREL_V1_HOME` to the resource directory containing `cache` and `dow`. To evaluate the final model on the Top3 task, run the following commands.

```bash
export ZEROREL_V1_HOME=/path/to/resources
python main.py final top3
```

You can store checkpoints anywhere and specify a file directly with `--checkpoint`. The program matches the file's SHA-256 checksum against `checkpoints.json` to identify the task and stage, even if you rename the file. This also distinguishes standalone Stage 2 and final checkpoints that share the same filename. Run any one of the following commands.

```bash
python main.py --checkpoint "$ZEROREL_V1_HOME/cache/align_checkpoints/top3/top3_align.pt"
python main.py --checkpoint "$ZEROREL_V1_HOME/cache/cell_checkpoints/top3/top3_cell.pt"
python main.py --checkpoint "$ZEROREL_V1_HOME/cache/aligned_cell_checkpoints/top3/top3_cell.pt"
```

To use your own compatible checkpoint, specify the stage, task, and file path together, as in `python main.py final top3 --checkpoint /path/to/model.pt`. The program issues a warning for unregistered checkpoints. It strictly checks all parameters required for inference against the selected configuration and ignores extra modules that inference does not use. If a registered checkpoint does not match the selected stage or task, the program exits.

## Required Resources

The code package excludes model checkpoints, datasets, cached graph features, and previous predictions. Prepare only the resources needed for your chosen task.

- **Model checkpoints.** Use a full PyTorch `state_dict` containing the graph encoder, projection layer, Llama-3.2-1B weights, LoRA parameters, and persistent buffers. The fixed prompts and their token IDs are stored in `prompts.json`. You do not need to download the base Llama model or tokenizer separately or load a checkpoint from an earlier stage. A LoRA adapter alone is insufficient for inference.
- **Data.** Use a reindexed [RelBench](https://relbench.stanford.edu/) database in Parquet format with primary key, foreign key, and timestamp metadata. Provide the task's `test.parquet`, `val.parquet`, or both, depending on which splits you want to evaluate. Computing ROC AUC requires binary labels for each selected split. Inference never reads the task's training table.
- **Graph features.** You can reuse a trusted feature cache if the dataset version, table order, and encoding scheme match. If the cache is missing, the program builds features from the source tables and saves them to the feature directory. Rel-F1 and Rel-Avito use [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2). All other datasets use [average_word_embeddings_glove.6B.300d](https://huggingface.co/sentence-transformers/average_word_embeddings_glove.6B.300d). Place the complete directory for the required text model under `cache/`, preserving its original structure. You can omit the text model if you already have a complete feature cache. The feature directory for Rel-Amazon is named `rel-amazon-glove`. All other datasets use their original names.

For example, the following directory layout is sufficient to evaluate the final checkpoint on the Rel-F1 Top3 task using cached features.

```text
resources/
├── cache/
│   └── aligned_cell_checkpoints/top3/top3_cell.pt
└── dow/
    ├── relbench/rel-f1/
    │   ├── db/*.parquet
    │   └── tasks/driver-top3/test.parquet
    └── relbench_examples/rel-f1/materialized/*.pt
```

The `--root` option takes precedence over `ZEROREL_V1_HOME`. If neither is set, the program uses the project directory. You can also override individual directories with `--data-dir` for `dow/relbench`, `--feature-dir` for `dow/relbench_examples`, and `--text-dir` for the `cache` directory containing the text models.

## Commands by Task

Each command runs independently and uses the full test set by default. For the `user-churn` task, use `churn` for Rel-HM and `user-churn` for Rel-Amazon.

| Dataset | Task | Stage 1 | Standalone Stage 2 | Final model |
| --- | --- | --- | --- | --- |
| rel-f1 | driver-top3 | `python main.py stage1 top3` | `python main.py stage2 top3` | `python main.py final top3` |
| rel-f1 | driver-dnf | `python main.py stage1 dnf` | `python main.py stage2 dnf` | `python main.py final dnf` |
| rel-event | user-ignore | `python main.py stage1 ignore` | `python main.py stage2 ignore` | `python main.py final ignore` |
| rel-event | user-repeat | `python main.py stage1 repeat` | `python main.py stage2 repeat` | `python main.py final repeat` |
| rel-avito | user-visits | `python main.py stage1 visits` | `python main.py stage2 visits` | `python main.py final visits` |
| rel-avito | user-clicks | `python main.py stage1 clicks` | `python main.py stage2 clicks` | `python main.py final clicks` |
| rel-hm | user-churn | `python main.py stage1 churn` | `python main.py stage2 churn` | `python main.py final churn` |
| rel-stack | user-engagement | `python main.py stage1 engagement` | `python main.py stage2 engagement` | `python main.py final engagement` |
| rel-stack | user-badge | `python main.py stage1 badge` | `python main.py stage2 badge` | `python main.py final badge` |
| rel-trial | study-outcome | `python main.py stage1 outcome` | `python main.py stage2 outcome` | `python main.py final outcome` |
| rel-amazon | user-churn | `python main.py stage1 user-churn` | `python main.py stage2 user-churn` | `python main.py final user-churn` |
| rel-amazon | item-churn | `python main.py stage1 item-churn` | `python main.py stage2 item-churn` | `python main.py final item-churn` |


## Output and Reproducibility

By default, the program prints the sample count and reports ROC AUC as a percentage. Use `--split val` to evaluate only the validation set. Use `--split both` to load the checkpoint once and evaluate the validation and test sets separately. Add `--output-dir` to export predictions to CSV in the original query order. Each row contains the entity ID, query time, and positive-class score (`score`).

```bash
python main.py final top3 --split both --output-dir outputs
```

If you have only entity IDs and query times, use `--predict-only` to skip label loading and evaluation. The following command writes predictions to `outputs/final_top3_test.csv`.

```bash
python main.py final top3 --predict-only --output-dir outputs
```

- **Temporal sampling and labels.** Graph sampling uses the query time as the cutoff for timestamped nodes. Entities that are not yet visible at query time receive a zero vector as their graph embedding. The program uses downstream labels for evaluation only after it has generated all predictions for that split. Following the original temporal split, the `ignore` validation set includes only queries from 2012-11-14 to avoid overlap with test dates. The test set retains all queries.
- **Sampling and reproducibility.** The `tasks.json` file specifies neighbor sampling, temporal encoding, field processing, batch size, and readout for each stage. The sampling seed is 31415 for each split. The default thread count matches the original experiments. Multithreaded sampling can cause ROC AUC to vary. Use `--single-thread` to reduce sampling variability. Record the checkpoint checksum, runtime environment, and actual run parameters. Retraining with the same configuration may produce different results. Previously reported scores apply only to the checkpoints used in those experiments.
- **Device and memory.** The program uses CUDA by default. Set `CUDA_VISIBLE_DEVICES` to select a GPU or pass `--device cpu` to run on the CPU. If you run out of GPU memory, reduce the batch size with an option such as `--batch-size 8`. Changing the device, batch size, thread count, or feature cache may affect the output.
- **Trusted files and licenses.** Load only checkpoints and feature caches from trusted sources. The bundled RelBench and PyTorch Frame code retains the [RelBench license](relbench/LICENSE) and the [PyTorch Frame license](torch_frame/LICENSE), respectively.

---

## ZeroRel_v2 is coming soon. Stay tuned!
