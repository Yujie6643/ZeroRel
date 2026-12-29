import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import NeighborLoader

import torch_frame
from relbench.base import Database, Table
from relbench.modeling.graph import make_pkey_fkey_graph
from torch_frame.config import TextEmbedderConfig
from torch_frame import stype


class TextFeatures:
    def __init__(self, dataset, root):
        self.mpnet = dataset in ("rel-f1", "rel-avito")
        self.path = root / (
            "all-mpnet-base-v2" if self.mpnet else "average_word_embeddings_glove.6B.300d"
        )
        self.half_tables = {"customer", "review"} if dataset == "rel-amazon" else set()
        self.model = None
        self.dtype = torch.float32

    def load(self):
        if not self.path.is_dir():
            raise FileNotFoundError(f"Missing text encoder for uncached features: {self.path}")
        if self.mpnet:
            from sentence_transformers import SentenceTransformer
            from sentence_transformers.models import Normalize, Pooling, Transformer

            encoder = Transformer(str(self.path), max_seq_length=384)
            self.model = SentenceTransformer(
                modules=[encoder, Pooling(768), Normalize()], device=self.device
            )
        else:
            from safetensors.torch import load_file
            from sentence_transformers.models.tokenizer.WhitespaceTokenizer import (
                WhitespaceTokenizer,
            )

            folder = self.path / "0_WordEmbeddings"
            self.tokenizer = WhitespaceTokenizer.load(str(folder))
            self.model = load_file(str(folder / "model.safetensors"))["emb_layer.weight"]
            if len(self.tokenizer.vocab) != len(self.model):
                raise ValueError("GloVe vocabulary and weights do not match")

    @torch.no_grad()
    def __call__(self, texts):
        if self.model is None:
            self.load()
        if self.mpnet:
            return self.model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
        tokens = [self.tokenizer.tokenize(text) for text in texts]
        lengths = np.fromiter(map(len, tokens), dtype=np.int64, count=len(tokens))
        ids = np.fromiter(
            (v for line in tokens for v in line), dtype=np.int64, count=int(lengths.sum())
        )
        offsets = lengths.cumsum() - lengths
        return torch.nn.functional.embedding_bag(
            torch.from_numpy(ids), self.model, torch.from_numpy(offsets), mode="mean"
        )


def load_database(folder, schema, end, review_cached):
    tables = {}
    for name in schema:
        path = folder / (name + ".parquet")
        if not path.is_file():
            raise FileNotFoundError(f"Missing RelBench table: {path}")
        if name == "review":
            cols = ["review_time", "customer_id", "product_id", "verified", "rating"]
            if not review_cached:
                cols.extend(["review_text", "summary"])
            review = pd.read_parquet(path, columns=cols, filters=[("review_time", "<=", end)])
            tables[name] = Table(
                review, {"customer_id": "customer", "product_id": "product"}, time_col="review_time"
            )
        else:
            tables[name] = Table.load(path).upto(end)
    if "races" in tables and not pd.api.types.is_datetime64_any_dtype(tables["races"].df["time"]):
        races = tables["races"].df
        reference_day = pd.Timestamp("2026-04-08")
        races["time"] = reference_day + pd.to_timedelta(races["time"])
    for table in tables.values():
        for column, target in table.fkey_col_to_pkey_table.items():
            invalid = table.df[column] >= len(tables[target])
            if invalid.any():
                table.df.loc[invalid, column] = None
    return Database(tables)


def make_graph(args, task, options):
    ds = task["dataset"]
    schema = json.loads(Path(__file__).with_name("schemas.json").read_text())[ds]
    cache_name = "rel-amazon-glove" if ds == "rel-amazon" else ds
    cache = args.feature_dir / cache_name / "materialized"
    review_cached = (cache / "review.pt").is_file()
    db = load_database(
        args.data_dir / ds / "db", schema, pd.Timestamp(task["graph_end"]), review_cached
    )
    if ds == "rel-amazon" and review_cached:
        schema["review"] = {
            k: v for k, v in schema["review"].items() if k in db.table_dict["review"].df
        }
    types = {
        name: {col: torch_frame.stype(kind) for col, kind in fields.items()}
        for name, fields in schema.items()
    }
    embedder = TextFeatures(ds, args.text_dir)
    embedder.device = args.device
    cfg = TextEmbedderConfig(embedder, 128 if embedder.mpnet else 4096)
    graph, stats = make_pkey_fkey_graph(db, types, text_embedder_cfg=cfg, cache_dir=str(cache))
    respect_precision(graph, db)
    for name in graph.node_types:
        tf = graph[name].tf
        if len(db.table_dict[name]) != tf.num_rows:
            raise ValueError(f"Incompatible features for {ds}/{name} in {cache}")
    if options["drop_export_index"]:
        for name in ("event_attendees", "user_friends"):
            tf = graph[name].tf
            if "Unnamed: 0" in tf._col_to_stype_idx:
                kind, index = tf._col_to_stype_idx["Unnamed: 0"]
                tf.feat_dict[kind][:, index].zero_()
    return graph, stats


def respect_precision(g, db):
    for name in g.node_types:
        if "time" not in g[name]:
            continue
        table = db.table_dict[name]
        dates = table.df[table.time_col]
        if dates.isna().any():
            raise ValueError(f"Missing timestamp in {name}")
        if dates.dtype == np.dtype("datetime64[ns]"):
            g[name].time = torch.from_numpy(
                dates.dt.ceil("s").to_numpy("datetime64[s]").astype("int64")
            )


def check_batch(batch, entity):
    if "y" in batch[entity]:
        raise ValueError("Unexpected graph labels")
    for name, times in batch.time_dict.items():
        cutoff = batch[entity].seed_time[batch[name].batch]
        if not (times <= cutoff).all():
            raise ValueError(f"Future node sampled in {name}")


def visible_ids(g, entity, ids, times):
    if "time" not in g[entity]:
        return np.ones(len(ids), dtype=bool)
    return g[entity].time[torch.as_tensor(ids, dtype=torch.long)].cpu().numpy() <= times


def mask_features(tf, rows, columns):
    features = dict(tf.feat_dict)
    edited = set()
    for col in columns:
        kind, idx = tf._col_to_stype_idx[col]
        if kind not in edited:
            features[kind] = features[kind].clone()
            edited.add(kind)
        feat = features[kind]
        if kind == stype.numerical:
            feat[rows, idx] = float("nan")
        elif kind == stype.categorical:
            feat[rows, idx] = -1
        elif hasattr(feat, "values") and hasattr(feat, "offset"):
            feat.values[rows, feat.offset[idx] : feat.offset[idx + 1]] = 0
        else:
            raise TypeError(f"Unsupported masked feature {kind}, {col}")
    tf.feat_dict = features


def batches(graph, ids, times, entity, options, batch_size):
    neighbors = options["neighbors"]
    if "primary_relation" in options:
        primary = tuple(options["primary_relation"])
        if primary not in graph.edge_types:
            raise ValueError(f"Missing relation {primary}")
        first, second = neighbors
        limit = min(first, options["other_neighbors"])
        neighbors = {
            edge: [limit if edge[2] == entity and edge != primary else first, second]
            for edge in graph.edge_types
        }
    loader = NeighborLoader(
        graph,
        num_neighbors=neighbors,
        time_attr="time",
        input_nodes=(entity, torch.as_tensor(ids, dtype=torch.long)),
        input_time=torch.as_tensor(times, dtype=torch.long),
        batch_size=batch_size,
        temporal_strategy=options["strategy"],
        shuffle=False,
        num_workers=0,
    )
    offset = 0
    for batch in loader:
        node = batch[entity]
        n = len(node.seed_time)
        rows = slice(offset, offset + n)
        if not np.array_equal(node.n_id[:n].numpy(), ids[rows]) or not np.array_equal(
            node.seed_time.numpy(), times[rows]
        ):
            raise ValueError("Query order changed during graph sampling")
        offset += n
        check_batch(batch, entity)
        if options["mask_query_row"]:
            columns = [
                c for c, (kind, _) in node.tf._col_to_stype_idx.items() if kind != stype.timestamp
            ]
            mask_features(node.tf, node.n_id == node.n_id[:n][node.batch], columns)
        yield batch


def queries(path, task, split):
    columns = [task["entity_col"], task["time"]]
    query = pd.read_parquet(path, columns=columns).reset_index(drop=True)
    if split == "val" and "val_date" in task:
        query = query.loc[query[task["time"]] == pd.Timestamp(task["val_date"])]
    if query.empty or query.isna().any().any():
        raise ValueError(f"Empty query set or missing IDs or times in {path}")
    return query
