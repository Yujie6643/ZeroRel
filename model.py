import json
from contextlib import nullcontext
from pathlib import Path

import torch
from accelerate import init_empty_weights
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, LlamaConfig

from relbench.modeling.nn import HeteroEncoder, HeteroGraphSAGE, HeteroTemporalEncoder

ROOT = Path(__file__).resolve().parent


def decoder():
    config = LlamaConfig(**json.loads((ROOT / "llama.json").read_text()))
    with init_empty_weights(include_buffers=False):
        base = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float16)
    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        init_lora_weights=False,
        bias="none",
        task_type="CAUSAL_LM",
        inference_mode=True,
    )
    return get_peft_model(base, lora)


class ZeroRelV1(nn.Module):
    def __init__(self, graph, stats, options, tokens, answer_ids):
        super().__init__()
        self.readout = options["readout"]
        self.answer_ids = answer_ids
        channels = 128
        columns = {name: graph[name].tf.col_names_dict for name in graph.node_types}
        timed = [name for name in graph.node_types if "time" in graph[name]]
        self.encoder = HeteroEncoder(channels, columns, stats)
        self.temporal_encoder = HeteroTemporalEncoder(timed, channels)
        for layer in self.temporal_encoder.encoder_dict.values():
            layer.granularity = options["time_unit_days"]
        self.gnn = HeteroGraphSAGE(
            graph.node_types, graph.edge_types, channels, aggr="sum", num_layers=2
        )
        self.model = decoder()
        self.word_embedding = self.model.get_input_embeddings()
        dim = self.model.config.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(channels, 1024), nn.Sigmoid(), nn.Identity(), nn.Linear(1024, dim)
        )
        self.register_buffer(
            "prompt", torch.tensor([self.model.config.bos_token_id, *tokens]), persistent=False
        )

    def encode(self, batch, entity):
        if batch is None:
            layer = self.projector[0]
            return self.projector(layer.weight.new_zeros((1, layer.in_features)))
        times = batch[entity].seed_time
        features = self.encoder(batch.tf_dict)
        for name, values in self.temporal_encoder(times, batch.time_dict, batch.batch_dict).items():
            features[name] = features[name] + values
        nodes = self.gnn(features, batch.edge_index_dict)
        return self.projector(nodes[entity][: len(times)])

    @torch.inference_mode()
    def forward(self, batch, entity):
        nodes = self.encode(batch, entity)
        words = self.word_embedding(self.prompt).unsqueeze(0).expand(len(nodes), -1, -1)
        embeddings = torch.cat([words[:, :1], nodes[:, None], words[:, 1:]], dim=1)
        mask = torch.ones(embeddings.shape[:2], device=nodes.device, dtype=torch.long)
        if self.readout == "full":
            output = self.model(
                inputs_embeds=embeddings, attention_mask=mask, use_cache=False, return_dict=True
            )
            scores = output.logits[:, -1, self.answer_ids].float()
        else:
            lm = self.model.get_base_model()
            context = (
                torch.cuda.amp.autocast(dtype=torch.float16)
                if self.readout == "mixed" and nodes.is_cuda
                else nullcontext()
            )
            with context:
                output = lm.model(
                    inputs_embeds=embeddings, attention_mask=mask, use_cache=False, return_dict=True
                )
            head = lm.get_output_embeddings()
            scores = F.linear(output.last_hidden_state[:, -1].float(), head.weight[self.answer_ids])
        return (scores[:, 0] - scores[:, 1]).sigmoid()


@torch.inference_mode()
def load_model(graph, stats, key, stage, options, checkpoint, device):
    prompts = json.loads((ROOT / "prompts.json").read_text())
    tokens = prompts["prompts"][key]["align" if stage == "stage1" else "cell"]["ids"]
    answers = [prompts["answers"][word] for word in ("yes", "no")]
    model = ZeroRelV1(graph, stats, options, tokens, answers)
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True, mmap=True)
    modules = set(model._modules)
    weights = {k: v for k, v in state.items() if k.partition(".")[0] in modules}
    model.load_state_dict(weights, strict=True, assign=True)
    model.model.get_base_model().tie_weights()
    model.requires_grad_(False)
    model.to(device)
    return model.eval()
