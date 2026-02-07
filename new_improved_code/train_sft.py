import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset

from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

try:
    from peft import LoraConfig, get_peft_model, TaskType
    _PEFT_OK = True
except Exception:
    _PEFT_OK = False


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def has_chat_template(tok) -> bool:
    return bool(getattr(tok, "chat_template", None))


def render_chat(tok, messages: List[Dict[str, str]]) -> str:
    # IMPORTANT: add_generation_prompt=False to avoid template injecting "<think>" etc.
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def render_plain(user_text: str, assistant_text: str) -> str:
    return user_text + "\n" + assistant_text


class SFTPolicyDataset(Dataset):
    def __init__(self, data: List[Dict[str, Any]], tokenizer, max_len: int):
        self.data = data
        self.tok = tokenizer
        self.max_len = max_len
        self.use_chat = has_chat_template(tokenizer)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        ex = self.data[idx]
        messages = ex["messages"]
        assert isinstance(messages, list) and len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"

        user_msg = messages[0]["content"]
        assistant_msg = messages[1]["content"]

        if self.use_chat:
            # Prefix = user + assistant role marker with EMPTY content.
            # This avoids add_generation_prompt=True, which injected "<think>"
            prefix_text = render_chat(self.tok, [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": ""},  # assistant start only
            ])
            full_text = render_chat(self.tok, [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ])

            prefix_ids = self.tok(prefix_text, add_special_tokens=False)["input_ids"]
            full_enc = self.tok(
                full_text,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_len,
            )
            input_ids = full_enc["input_ids"]
            attention_mask = full_enc["attention_mask"]

            # labels: mask prefix tokens, learn the assistant content tokens
            labels = input_ids.copy()
            prompt_len = min(len(prefix_ids), len(labels))
            for i in range(prompt_len):
                labels[i] = -100

        else:
            # Plain fallback: prefix is user + newline, full is user + newline + assistant
            prefix_text = user_msg + "\n"
            full_text = render_plain(user_msg, assistant_msg)

            prefix_ids = self.tok(prefix_text, add_special_tokens=False)["input_ids"]
            full_enc = self.tok(
                full_text,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_len,
            )
            input_ids = full_enc["input_ids"]
            attention_mask = full_enc["attention_mask"]

            labels = input_ids.copy()
            prompt_len = min(len(prefix_ids), len(labels))
            for i in range(prompt_len):
                labels[i] = -100

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


@dataclass
class DataCollator:
    tokenizer: Any

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        input_ids = [f["input_ids"] for f in features]
        attention_mask = [f["attention_mask"] for f in features]
        labels = [f["labels"] for f in features]

        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            attention_mask, batch_first=True, padding_value=0
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=-100
        )
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model_name_or_path", required=True)
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_len", type=int, default=2048)

    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--weight_decay", type=float, default=0.0)

    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--fp16", action="store_true")

    ap.add_argument("--use_lora", action="store_true")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)

    ap.add_argument("--load_in_4bit", action="store_true")

    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model_kwargs = {}
    if args.load_in_4bit:
        model_kwargs.update(dict(load_in_4bit=True, device_map="auto"))
    else:
        model_kwargs.update(dict(device_map="auto"))

    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_kwargs)

    if args.use_lora:
        if not _PEFT_OK:
            raise RuntimeError("peft is not installed but --use_lora was set.")
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    train_data = read_jsonl(args.train_jsonl)
    train_ds = SFTPolicyDataset(train_data, tokenizer=tok, max_len=args.max_len)
    collator = DataCollator(tokenizer=tok)

    targs = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=10,
        save_strategy="no", #"epoch",
        bf16=args.bf16,
        fp16=args.fp16,
        report_to="none",
        optim="adamw_torch",
        lr_scheduler_type="cosine",
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        data_collator=collator,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)

    print(f"[train_sft] Done. Saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
