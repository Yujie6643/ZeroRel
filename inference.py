import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.seed import seed_everything

from data import batches, make_graph, queries, visible_ids
from model import load_model


@torch.inference_mode()
def predict(model, graph, query, task, options, device, batch_size):
    seed_everything(31415)
    entity = task["entity"]
    ids = query[task["entity_col"]].to_numpy(dtype=np.int64)
    times = query[task["time"]].to_numpy(dtype="datetime64[s]").astype(np.int64)
    if ids.min() < 0 or ids.max() >= graph[entity].tf.num_rows:
        raise ValueError("Query IDs do not match graph rows. Check the database and task versions.")
    visible = visible_ids(graph, entity, ids, times)
    scores = np.full(len(query), np.nan, dtype=np.float32)
    rows = np.flatnonzero(visible)
    if len(rows):
        offset = 0
        for batch in batches(graph, ids[rows], times[rows], entity, options, batch_size):
            pred = model(batch.to(device), entity).cpu().numpy()
            scores[rows[offset : offset + len(pred)]] = pred
            offset += len(pred)
    if not visible.all():
        scores[~visible] = model(None, entity).item()
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete or non-finite predictions")
    return scores


def run(args, task, options):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select a visible GPU or pass --device cpu.")
    torch.set_num_threads(options["threads"])
    if options["deterministic"]:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    seed_everything(42)
    splits = ["val", "test"] if args.split == "both" else [args.split]
    folder = args.data_dir / task["dataset"] / "tasks" / task["name"]
    paths = {s: folder / f"{s}.parquet" for s in splits}
    inputs = {s: queries(p, task, s) for s, p in paths.items()}
    batch_size = args.batch_size or options["eval_batch"]
    print(
        f"{args.stage} | {task['dataset']}/{task['name']} | {args.device} | batch {batch_size}",
        flush=True,
    )
    graph, stats = make_graph(args, task, options)
    model = load_model(graph, stats, args.task, args.stage, options, args.checkpoint, args.device)
    for split, query in inputs.items():
        scores = predict(model, graph, query, task, options, args.device, batch_size)
        report = f"{split} | n={len(scores)}"
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            out = args.output_dir / f"{args.stage}_{args.task}_{split}.csv"
            query.assign(score=scores).to_csv(out, index=False)
            report += f" | {out}"
        if not args.predict_only:
            target = task["target"]
            if target not in pq.read_schema(paths[split]).names:
                raise ValueError(
                    f"Missing {target} in {paths[split]}. Use --predict-only --output-dir DIR for unlabeled queries."
                )
            labels = (
                pd.read_parquet(paths[split], columns=[target])[target]
                .reset_index(drop=True)
                .loc[query.index]
            )
            if len(labels) != len(scores) or set(labels.unique()) != {0, 1}:
                raise ValueError(f"Invalid or missing binary labels for {split}")
            report += f" | ROC AUC={100 * roc_auc_score(labels, scores):.6f}%"
        print(report, flush=True)
