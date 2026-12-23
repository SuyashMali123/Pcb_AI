# %% [markdown]
# # pcb-ai model A: QLoRA fine-tune (Kaggle / Colab)
#
# Teaches a small open model to read datasheet page text and answer with JSON:
# package dimensions (`dims` task) and pin tables (`pins` task). The prompts come from
# `pcbai/llm.py` in the repository, so training and local inference use the same text.
#
# **Before running**
# 1. On your PC: `python -m data_pipeline.build_training_set` -> `data/training/{train,val,test}.jsonl`.
# 2. Kaggle -> Datasets -> New dataset -> upload those three files, **visibility: Private**
#    (they contain datasheet text, which must not be published). Name it e.g. `pcbai-model-a-data`.
# 3. New notebook -> File -> Import notebook -> `training/model_a_qlora.ipynb`.
#    Settings: Accelerator **GPU T4 x2** (one is used), Internet **on**. Add your dataset (Add input).
# 4. Run all. About 1.5-3 h on a T4 for the 1.5B model and the default data size.
#
# **Output** (in /kaggle/working, download from the Output tab):
# `model-a/adapter/` (LoRA), `model-a/model-a.q8_0.gguf` (for llama.cpp / Ollama on your PC),
# `model-a/Modelfile`, `model-a/eval.json`.

# %%
import os
import subprocess
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")    # one GPU: a 4-bit model cannot be split by DataParallel
SMOKE = os.environ.get("PCBAI_SMOKE") == "1"          # tiny CPU run used to test this notebook
IN_KAGGLE = os.path.exists("/kaggle")
if IN_KAGGLE or os.environ.get("COLAB_RELEASE_TAG"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.46", "peft>=0.13",
                    "accelerate>=1.0", "bitsandbytes>=0.44", "datasets", "gguf", "sentencepiece"], check=True)

# %%
CFG = dict(
    base_model="Qwen/Qwen2.5-1.5B-Instruct",   # or Qwen/Qwen2.5-3B-Instruct (16 GB RAM on the PC)
    max_len=3072,                              # tokens; longer samples are skipped
    epochs=2,
    lr=2e-4,
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    batch_size=1,
    grad_accum=16,
    eval_samples=200,                          # test samples generated for the report
    out_dir="/kaggle/working/model-a" if IN_KAGGLE else "build/model-a",
    repo="https://github.com/SuyashMali123/Pcb_AI.git",
)
if SMOKE:
    CFG.update(base_model="Qwen/Qwen2.5-0.5B-Instruct", max_len=1024, epochs=1, grad_accum=1,
               eval_samples=2, out_dir=os.environ.get("PCBAI_SMOKE_OUT", "build/model-a-smoke"))
os.makedirs(CFG["out_dir"], exist_ok=True)
print(CFG)

# %% [markdown]
# ## Code from the repository (prompts and answer parsing)

# %%
import glob
import json
import random

if os.path.exists("pcbai/llm.py"):
    REPO = os.getcwd()
else:
    REPO = "/kaggle/working/Pcb_AI" if IN_KAGGLE else os.path.abspath("Pcb_AI")
    if not os.path.exists(REPO):
        subprocess.run(["git", "clone", "--depth", "1", CFG["repo"], REPO], check=True)
sys.path.insert(0, REPO)
from pcbai.llm import new_report, score, summary  # noqa: E402


def find_data() -> str:
    for pattern in (os.path.join(os.environ.get("PCBAI_DATA", "/nonexistent"), "train.jsonl"), "/kaggle/input/*/train.jsonl", "/kaggle/input/*/*/train.jsonl", "data/training/train.jsonl",
                    os.path.join(REPO, "data/training/train.jsonl")):
        hits = glob.glob(pattern)
        if hits:
            return os.path.dirname(hits[0])
    raise FileNotFoundError("train.jsonl not found: add your private dataset as an input")


DATA = find_data()
splits = {}
for name in ("train", "val", "test"):
    with open(os.path.join(DATA, f"{name}.jsonl"), encoding="utf-8") as fh:
        splits[name] = [json.loads(line) for line in fh if line.strip()]
if SMOKE:
    random.seed(0)
    splits = {k: random.sample(v, min(len(v), 8 if k == "train" else 2)) for k, v in splits.items()}
print({k: len(v) for k, v in splits.items()})

# %% [markdown]
# ## Tokenise: the loss is on the answer only

# %%
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

_v = tuple(int(x) for x in transformers.__version__.split(".")[:2])
DTYPE_KW = "dtype" if _v >= (4, 56) else "torch_dtype"

tok = AutoTokenizer.from_pretrained(CFG["base_model"])
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def encode(sample: dict) -> dict | None:
    msgs = sample["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs, tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(f_ids) > CFG["max_len"] or f_ids[:len(p_ids)] != p_ids:
        return None
    return {"input_ids": f_ids, "labels": [-100] * len(p_ids) + f_ids[len(p_ids):]}


enc = {}
for name in ("train", "val"):
    rows = [e for e in (encode(s) for s in splits[name]) if e]
    enc[name] = rows
    print(name, len(rows), "kept of", len(splits[name]))


class Collate:
    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), tok.pad_token_id)
        labels = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            att[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": att}

# %% [markdown]
# ## Model: 4-bit base + LoRA on every linear layer

# %%
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

GPU = torch.cuda.is_available()
if GPU:
    from transformers import BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(CFG["base_model"], quantization_config=bnb, device_map={"": 0},
                                                 **{DTYPE_KW: torch.float16})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
else:  # smoke test on CPU: no quantisation
    model = AutoModelForCausalLM.from_pretrained(CFG["base_model"], **{DTYPE_KW: torch.float32})
lora = LoraConfig(r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"], lora_dropout=CFG["lora_dropout"], task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
model.print_trainable_parameters()

# %%
import inspect
import math

from transformers import Trainer, TrainingArguments

steps_per_epoch = math.ceil(len(enc["train"]) / (CFG["batch_size"] * CFG["grad_accum"]))
wanted = dict(
    output_dir=os.path.join(CFG["out_dir"], "checkpoints"),
    num_train_epochs=CFG["epochs"],
    per_device_train_batch_size=CFG["batch_size"],
    per_device_eval_batch_size=CFG["batch_size"],
    gradient_accumulation_steps=CFG["grad_accum"],
    learning_rate=CFG["lr"],
    lr_scheduler_type="cosine",
    warmup_steps=max(1, int(0.03 * steps_per_epoch * CFG["epochs"])),
    logging_steps=10 if not SMOKE else 1,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=1,
    fp16=GPU,
    gradient_checkpointing=GPU,
    group_by_length=True,
    report_to="none",
    max_steps=2 if SMOKE else -1,
    remove_unused_columns=False,
)
known = set(inspect.signature(TrainingArguments.__init__).parameters)
if "eval_strategy" not in known and "evaluation_strategy" in known:      # transformers < 4.41
    wanted["evaluation_strategy"] = wanted.pop("eval_strategy")
dropped = sorted(k for k in wanted if k not in known)
if dropped:
    print("this transformers version has no", dropped, "- left out")
args = TrainingArguments(**{k: v for k, v in wanted.items() if k in known})
trainer = Trainer(model=model, args=args, train_dataset=enc["train"], eval_dataset=enc["val"], data_collator=Collate())
trainer.train()
adapter_dir = os.path.join(CFG["out_dir"], "adapter")
model.save_pretrained(adapter_dir)
tok.save_pretrained(adapter_dir)
print("adapter saved to", adapter_dir)

# %% [markdown]
# ## Evaluate on the test split (real datasheet pages only)

# %%
model.eval()
if GPU:
    model.config.use_cache = True
report = new_report()
test = splits["test"][: CFG["eval_samples"]]
for s in test:
    msgs = s["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=1536 if s["task"] == "pins" else 512, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    answer = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    if not score(report, s["task"], answer, msgs[-1]["content"]):
        print("unparsed:", s["id"], answer[:200])
report["summary"] = summary(report)
print(json.dumps(report, indent=1))
with open(os.path.join(CFG["out_dir"], "eval.json"), "w") as fh:
    json.dump({"config": CFG, **report}, fh, indent=1)

# %% [markdown]
# ## Merge the adapter and export GGUF for llama.cpp / Ollama on the PC

# %%
import gc

from peft import PeftModel

del model, trainer
gc.collect()
if GPU:
    torch.cuda.empty_cache()
base = AutoModelForCausalLM.from_pretrained(CFG["base_model"], device_map={"": "cpu"}, **{DTYPE_KW: torch.float16})
merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
merged_dir = os.path.join(CFG["out_dir"], "merged")
merged.save_pretrained(merged_dir, safe_serialization=True)
tok.save_pretrained(merged_dir)
del base, merged
gc.collect()

llama = os.path.join(os.path.dirname(CFG["out_dir"]), "llama.cpp")
if not os.path.exists(llama):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", llama], check=True)
gguf = os.path.join(CFG["out_dir"], "model-a.q8_0.gguf")
subprocess.run([sys.executable, os.path.join(llama, "convert_hf_to_gguf.py"), merged_dir,
                "--outfile", gguf, "--outtype", "q8_0"], check=True)
with open(os.path.join(CFG["out_dir"], "Modelfile"), "w") as fh:
    fh.write("FROM ./model-a.q8_0.gguf\nPARAMETER temperature 0\nPARAMETER num_ctx 4096\n")
print("GGUF:", gguf, round(os.path.getsize(gguf) / 1e9, 2), "GB")
if IN_KAGGLE:
    import shutil
    shutil.rmtree(merged_dir)                         # keep the output small: adapter + gguf
    shutil.rmtree(os.path.join(CFG["out_dir"], "checkpoints"), ignore_errors=True)
