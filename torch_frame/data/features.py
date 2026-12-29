from collections import defaultdict
from pathlib import Path

import torch

import torch_frame
from torch_frame import stype
from torch_frame.data import MultiEmbeddingTensor, MultiNestedTensor, TensorFrame
from torch_frame.data.mapper import (
    CategoricalTensorMapper,
    EmbeddingTensorMapper,
    MultiCategoricalTensorMapper,
    NumericalTensorMapper,
    TimestampTensorMapper,
)
from torch_frame.data.stats import StatType, compute_col_stats


def column_mapper(kind, stats, text):
    if kind == stype.numerical:
        return NumericalTensorMapper()
    if kind == stype.categorical:
        return CategoricalTensorMapper(stats[StatType.COUNT][0])
    if kind == stype.multicategorical:
        return MultiCategoricalTensorMapper(stats[StatType.MULTI_COUNT][0])
    if kind == stype.timestamp:
        return TimestampTensorMapper(format=None)
    if kind == stype.text_embedded:
        if text is None:
            raise ValueError("Missing text encoder for graph features")
        return EmbeddingTensorMapper(text.text_embedder, text.batch_size)
    raise ValueError(f"Unsupported graph column type: {kind}")


def table_features(df, schema, text, path):
    missing = set(schema).difference(df.columns)
    if missing:
        raise ValueError(f"Missing graph columns: {sorted(missing)}")
    if path is not None and Path(path).is_file():
        return torch_frame.load(path)
    stats = {col: compute_col_stats(df[col], kind) for col, kind in schema.items()}
    columns = defaultdict(list)
    for col, kind in schema.items():
        columns[kind.parent].append(col)
    features = {}
    for kind, names in columns.items():
        names.sort()
        values = [column_mapper(schema[col], stats[col], text).forward(df[col]) for col in names]
        if kind == stype.embedding:
            features[kind] = MultiEmbeddingTensor.cat(values, dim=1)
            for col, width in zip(names, features[kind].offset.diff().tolist()):
                stats[col][StatType.EMB_DIM] = width
        elif kind == stype.multicategorical:
            features[kind] = MultiNestedTensor.cat(values, dim=1)
        else:
            features[kind] = torch.stack(values, dim=1)
        del values
    frame = TensorFrame(features, dict(columns))
    if path is not None:
        torch_frame.save(frame, stats, path)
    return frame, stats
