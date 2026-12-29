import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from torch_geometric.utils import sort_edge_index

from relbench.base import Database
from relbench.modeling.utils import remove_pkey_fkey, to_unix_time
from torch_frame import stype
from torch_frame.config import TextEmbedderConfig
from torch_frame.data.features import table_features
from torch_frame.data.stats import StatType


def make_pkey_fkey_graph(
    db: Database,
    col_to_stype_dict: Dict[str, Dict[str, stype]],
    text_embedder_cfg: Optional[TextEmbedderConfig] = None,
    cache_dir: Optional[str] = None,
) -> Tuple[HeteroData, Dict[str, Dict[str, Dict[StatType, Any]]]]:
    data = HeteroData()
    col_stats_dict = dict()
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
    for table_name, table in db.table_dict.items():
        df = table.df
        if table.pkey_col is not None:
            assert (df[table.pkey_col].values == np.arange(len(df))).all()
        col_to_stype = col_to_stype_dict[table_name]
        remove_pkey_fkey(col_to_stype, table)
        if len(col_to_stype) == 0:
            col_to_stype = {"__const__": stype.numerical}
            fkey_dict = {key: df[key] for key in table.fkey_col_to_pkey_table}
            df = pd.DataFrame({"__const__": np.ones(len(table.df)), **fkey_dict})
        path = None if cache_dir is None else os.path.join(cache_dir, f"{table_name}.pt")
        if text_embedder_cfg is not None and hasattr(
            text_embedder_cfg.text_embedder, "half_tables"
        ):
            text_embedder_cfg.text_embedder.dtype = (
                torch.float16
                if table_name in text_embedder_cfg.text_embedder.half_tables
                else torch.float32
            )
        if path is None or os.path.isfile(path):
            frame, stats = table_features(df, col_to_stype, text_embedder_cfg, path)
        else:
            import tempfile

            with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
                pending = os.path.join(tmp, f"{table_name}.pt")
                frame, stats = table_features(df, col_to_stype, text_embedder_cfg, pending)
                os.replace(pending, path)
        data[table_name].tf = frame
        col_stats_dict[table_name] = stats
        if table.time_col is not None:
            data[table_name].time = torch.from_numpy(to_unix_time(table.df[table.time_col]))
        for fkey_name, pkey_table_name in table.fkey_col_to_pkey_table.items():
            pkey_index = df[fkey_name]
            mask = ~pkey_index.isna()
            fkey_index = torch.arange(len(pkey_index))
            pkey_index = torch.from_numpy(pkey_index[mask].astype(int).values)
            fkey_index = fkey_index[torch.from_numpy(mask.values)]
            assert (pkey_index < len(db.table_dict[pkey_table_name])).all()
            edge_index = torch.stack([fkey_index, pkey_index], dim=0)
            edge_type = (table_name, f"f2p_{fkey_name}", pkey_table_name)
            data[edge_type].edge_index = sort_edge_index(edge_index)
            edge_index = torch.stack([pkey_index, fkey_index], dim=0)
            edge_type = (pkey_table_name, f"rev_f2p_{fkey_name}", table_name)
            data[edge_type].edge_index = sort_edge_index(edge_index)
    data.validate()
    return (data, col_stats_dict)
