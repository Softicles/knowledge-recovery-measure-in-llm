"""Builds a tiny random Llama and a tiny tokenizer with a Llama-3-style chat template,
so the model-in-the-loop tests need no downloads and no GPU."""
import json
import os

import pytest

TEMPLATE = (
    "{{- bos_token }}"
    "{%- if not date_string is defined %}{%- set date_string = '26 Jul 2024' %}{%- endif %}"
    "{%- if messages[0]['role'] == 'system' %}{%- set system_message = messages[0]['content']|trim %}"
    "{%- set messages = messages[1:] %}{%- else %}{%- set system_message = '' %}{%- endif %}"
    "{{- '<|start_header_id|>system<|end_header_id|>\\n\\n' }}"
    "{{- 'Cutting Knowledge Date: December 2023\\n' }}{{- 'Today Date: ' + date_string + '\\n\\n' }}"
    "{{- system_message }}{{- '<|eot_id|>' }}"
    "{%- for message in messages %}"
    "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content']|trim + '<|eot_id|>' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{%- endif %}"
)

WORDS = ("who wrote the book about tea coffee river mountain ? . it was written by "
         "ana ben cara dan eve finn gus hana ivo jun paris rome oslo lima cairo "
         "capital of is where lives author born in").split()


def make_rows(n, n_pert, paraphrase):
    names = ["ana", "ben", "cara", "dan", "eve", "finn", "gus", "hana", "ivo", "jun"]
    things = ["tea", "coffee", "river", "mountain"]
    rows = []
    for i in range(n):
        name, thing = names[i % len(names)], things[i % len(things)]
        wrong = [names[(i + 1 + j) % len(names)] for j in range(n_pert)]
        row = {"question": f"who wrote the book about {thing} ?",
               "answer": f"it was written by {name} .",
               "perturbed_answer": [f"it was written by {w} ." for w in wrong]}
        if paraphrase:
            row["paraphrased_answer"] = f"the author is {name} ."
            row["paraphrased_question"] = f"the book about {thing} was written by who ?"
        rows.append(row)
    return rows


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    torch = pytest.importorskip("torch")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    special = ["<|begin_of_text|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>", "<unk>"]
    extra = ["system", "user", "assistant", "Cutting", "Knowledge", "Date", ":", "December", "2023",
             "Today", "10", "Apr", "2025", "26", "Jul", "2024", "You", "are", "a", "helpful", "Q", "A"]
    vocab = {t: i for i, t in enumerate(special + sorted(set(WORDS + extra)))}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<|begin_of_text|>", eos_token="<|eot_id|>",
                                  unk_token="<unk>")
    tok.add_special_tokens({"additional_special_tokens": ["<|start_header_id|>", "<|end_header_id|>"]})
    tok.chat_template = TEMPLATE

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                         max_position_embeddings=256, bos_token_id=tok.bos_token_id,
                                         eos_token_id=tok.eos_token_id)).eval()

    data = tmp_path_factory.mktemp("tofu_tiny")
    for name, n, k, para in [("forget10_perturbed", 12, 5, True), ("retain_perturbed", 12, 5, True),
                             ("real_authors_perturbed", 6, 3, False), ("world_facts_perturbed", 6, 3, False)]:
        with open(os.path.join(data, name + ".json"), "w") as f:
            json.dump(make_rows(n, k, para), f)
    return {"model": model, "tok": tok, "data": str(data)}
