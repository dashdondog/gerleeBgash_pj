"""
============================================================
 Common Voice Mongolian → Whisper Fine-tuning
 Mac M1/M2/M3/M4 (MPS) дээр ажиллана
 Файл: finetune.py
============================================================

Суулгах:
    pip install transformers datasets accelerate librosa
    pip install soundfile jiwer evaluate tensorboard pandas
"""

import os
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import torch
import librosa
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Any

from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
from datasets import Dataset as HFDataset
import evaluate

# ─────────────────────────────────────────
# ТОХИРГОО  ← зөвхөн энд засна
# ─────────────────────────────────────────
CONFIG = {
    # ✅ train.tsv биш, mn фолдер хүртэл
    "data_dir":      "/Users/dashdondoggansaikhan/Documents/Gerlee_Bgsh_pj/cv-corpus-24.0-2025-12-05/mn",
    "model_name":    "openai/whisper-small",   # large-v3 Mac-д хэт удаан
    "output_dir":    "whisper-mn-finetuned",
    "language":      "mongolian",
    "task":          "transcribe",
    "max_train":     5000,   # None болговол бүгдийг ашиглана
    "val_split":     0.1,    # 10% validation болгоно
    "batch_size":    1,
    "grad_accum":    16,
    "learning_rate": 5e-6,
    "epochs":        5,
    "max_length":    225,
}

# ─────────────────────────────────────────
# 1. Датa ачааллах — train.tsv-г хуваана
# ─────────────────────────────────────────
def load_data(data_dir: str, max_samples=None, val_split=0.1):
    # ✅ train.tsv зөвхөн ашиглана
    tsv_path = os.path.join(data_dir, "train.tsv")
    df = pd.read_csv(tsv_path, sep="\t")[["path", "sentence"]].dropna()
    df["path"] = df["path"].apply(
        lambda x: os.path.join(data_dir, "clips", x)
    )
    df = df[df["path"].apply(os.path.exists)].reset_index(drop=True)

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    if max_samples:
        df = df.head(max_samples)

    # Train / Validation хуваах
    split_idx = int(len(df) * (1 - val_split))
    train_df = df[:split_idx].reset_index(drop=True)
    val_df   = df[split_idx:].reset_index(drop=True)

    print(f"   ✅ Train: {len(train_df)} жишээ")
    print(f"   ✅ Val:   {len(val_df)} жишээ")
    return train_df, val_df

# ─────────────────────────────────────────
# 2. Аудио боловсруулах
# ─────────────────────────────────────────
def prepare_dataset(df: pd.DataFrame, processor: WhisperProcessor) -> list:
    print(f"🔄 {len(df)} жишээ боловсруулж байна...")
    results = []
    errors = 0
    for i, row in df.iterrows():
        try:
            audio, _ = librosa.load(row["path"], sr=16000)
            features = processor.feature_extractor(
                audio, sampling_rate=16000, return_tensors="np"
            ).input_features[0]
            labels = processor.tokenizer(
                row["sentence"],
                max_length=CONFIG["max_length"],
                truncation=True,
            ).input_ids
            results.append({"input_features": features, "labels": labels})
        except Exception as e:
            errors += 1
    if errors:
        print(f"   ⚠️  {errors} файл уншиж чадсангүй")
    print(f"   ✅ {len(results)} жишээ бэлэн")
    return results

# ─────────────────────────────────────────
# 3. Data Collator
# ─────────────────────────────────────────
@dataclass
class DataCollator:
    processor: Any

    def __call__(self, features):
        inputs = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features],
            return_tensors="pt"
        )
        labels_batch = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features],
            return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all():
            labels = labels[:, 1:]
        inputs["labels"] = labels
        return inputs

# ─────────────────────────────────────────
# 4. WER үнэлгээ
# ─────────────────────────────────────────
wer_metric = evaluate.load("wer")

def compute_metrics(pred, processor):
    pred_ids  = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    pred_str  = processor.batch_decode(pred_ids,  skip_special_tokens=True)
    label_str = processor.batch_decode(label_ids, skip_special_tokens=True)
    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": round(wer * 100, 2)}

# ─────────────────────────────────────────
# ҮНДСЭН АЖИЛЛАГАА
# ─────────────────────────────────────────
def main():
    cfg = CONFIG

    # ── Device ──────────────────────────────────────────────────────────
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"{'🍎 Mac MPS' if device == 'mps' else '💻 CPU'} ашиглаж байна")

    # ── Processor + Model ───────────────────────────────────────────────
    print(f"\n📦 {cfg['model_name']} ачааллаж байна...")
    processor = WhisperProcessor.from_pretrained(
        cfg["model_name"], language=cfg["language"], task=cfg["task"]
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        cfg["model_name"],
        torch_dtype=torch.float32,
    )
    model.generation_config.language = cfg["language"]
    model.generation_config.task     = cfg["task"]
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model = model.to(device)
    print(f"   ✅ Загвар {device.upper()} дээр ачааллагдлаа")

    # ── Датa ────────────────────────────────────────────────────────────
    print("\n📂 Common Voice датa ачааллаж байна...")
    train_df, val_df = load_data(
        cfg["data_dir"],
        max_samples=cfg["max_train"],
        val_split=cfg["val_split"]
    )
    train_dataset = HFDataset.from_list(prepare_dataset(train_df, processor))
    eval_dataset  = HFDataset.from_list(prepare_dataset(val_df,   processor))

    # ── Training Args ───────────────────────────────────────────────────
    training_args = Seq2SeqTrainingArguments(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["learning_rate"],
        num_train_epochs=cfg["epochs"],
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        predict_with_generate=True,
        generation_max_length=cfg["max_length"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        fp16=False,
        bf16=False,
        dataloader_pin_memory=False,
        report_to="tensorboard",
        save_total_limit=2,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollator(processor=processor),
        compute_metrics=lambda p: compute_metrics(p, processor),
        processing_class=processor.feature_extractor,
    )

    print("\n🚀 Fine-tuning эхэллээ...")
    print(f"   Загвар:       {cfg['model_name']}")
    print(f"   Сургах:       {len(train_dataset)} жишээ")
    print(f"   Үнэлэх:       {len(eval_dataset)} жишээ")
    print(f"   Epoch:        {cfg['epochs']}")
    print(f"   Batch size:   {cfg['batch_size']} (grad_accum={cfg['grad_accum']})")
    print(f"   Device:       {device.upper()}\n")

    trainer.train()

    print(f"\n💾 Загвар хадгалж байна → {cfg['output_dir']}")
    trainer.save_model(cfg["output_dir"])
    processor.save_pretrained(cfg["output_dir"])
    print("✅ Fine-tuning дууслаа!")
    print(f"\n💡 benchmark.py-д ашиглахын тулд:")
    print(f'   "path": "{cfg["output_dir"]}"')

if __name__ == "__main__":
    main()