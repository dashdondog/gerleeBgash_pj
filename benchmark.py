"""
============================================================
 Whisper Монгол Benchmark — Base vs Fine-tuned харьцуулалт
 train.tsv-аас test өгөгдөл авч WER хэмжих
 Файл: benchmark.py
============================================================
"""

import os
import time
import torch
import librosa
import pandas as pd
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import evaluate

# ─────────────────────────────────────────
# ТОХИРГОО
# ─────────────────────────────────────────
CONFIG = {
    # ✅ mn фолдер хүртэл — train.tsv биш
    "data_dir":     "/Users/dashdondoggansaikhan/Documents/Gerlee_Bgsh_pj/cv-corpus-24.0-2025-12-05/mn",
    "test_samples": 200,
    "models": [
        {
            "name": "Whisper Small (Base)",
            "path": "openai/whisper-small",
        },
        {
            "name": "Whisper Small (Fine-tuned 🇲🇳)",
            "path": "whisper-mn-finetuned",
        },
    ],
    "language":     "mongolian",
    "output_excel": "benchmark_results.xlsx",
}

# ─────────────────────────────────────────
# 1. Test датa ачааллах — train.tsv-аас авна
# ─────────────────────────────────────────
def load_test_data(data_dir: str, max_samples: int) -> pd.DataFrame:
    # ✅ test.tsv байхгүй тул train.tsv-ийн сүүлийн хэсгийг test болгоно
    tsv = os.path.join(data_dir, "train.tsv")
    df = pd.read_csv(tsv, sep="\t")[["path", "sentence"]].dropna()
    df["path"] = df["path"].apply(
        lambda x: os.path.join(data_dir, "clips", x)
    )
    df = df[df["path"].apply(os.path.exists)].reset_index(drop=True)

    # Сүүлийн 10%-г test болгоно (finetune-д ашиглаагүй хэсэг)
    test_start = int(len(df) * 0.9)
    df = df[test_start:].head(max_samples).reset_index(drop=True)

    print(f"✅ Test датa: {len(df)} жишээ")
    return df

# ─────────────────────────────────────────
# 2. Нэг загвараар бүгдийг транскрипц
# ─────────────────────────────────────────
def run_benchmark(model_cfg: dict, df: pd.DataFrame) -> dict:
    name = model_cfg["name"]
    path = model_cfg["path"]

    print(f"\n{'='*50}")
    print(f"🔍 Туршиж байна: {name}")
    print(f"{'='*50}")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(path, language="mongolian", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(path).to(device)
    model.eval()

    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")
    predictions, references = [], []
    exact_matches = 0
    sample_rows = []
    total_time = 0

    for i, row in df.iterrows():
        try:
            audio, _ = librosa.load(row["path"], sr=16000)
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)

            t0 = time.time()
            with torch.no_grad():
                pred_ids = model.generate(
                    inputs,
                    language="mongolian",
                    task="transcribe",
                    max_new_tokens=225,
                )
            elapsed = time.time() - t0
            total_time += elapsed

            pred_text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
            ref_text  = row["sentence"].strip()

            predictions.append(pred_text)
            references.append(ref_text)

            # Exact match шалгах
            if pred_text.lower() == ref_text.lower():
                exact_matches += 1

            sample_wer = wer_metric.compute(
                predictions=[pred_text], references=[ref_text]
            ) * 100
            sample_cer = cer_metric.compute(
                predictions=[pred_text], references=[ref_text]
            ) * 100
            # Accuracy: WER-ийн эсрэг (1 үг зөв = 1 accuracy)
            sample_acc = max(0, round(100 - sample_wer, 1))

            sample_rows.append({
                "№":            i + 1,
                "Оролт текст":  ref_text,
                "Таамаглал":    pred_text,
                "Accuracy (%)": sample_acc,
                "WER (%)":      round(sample_wer, 1),
                "CER (%)":      round(sample_cer, 1),
                "Хугацаа (с)":  round(elapsed, 2),
            })

            if (i + 1) % 20 == 0:
                partial_wer = wer_metric.compute(
                    predictions=predictions, references=references
                ) * 100
                partial_acc = max(0, 100 - partial_wer)
                print(f"   [{i+1}/{len(df)}] Accuracy: {partial_acc:.1f}%  WER: {partial_wer:.1f}%")

        except Exception as e:
            print(f"   ⚠️  {i}: {e}")

    overall_wer      = wer_metric.compute(predictions=predictions, references=references) * 100
    overall_cer      = cer_metric.compute(predictions=predictions, references=references) * 100
    overall_accuracy = max(0, 100 - overall_wer)
    exact_accuracy   = exact_matches / len(predictions) * 100 if predictions else 0
    avg_time         = total_time / len(predictions) if predictions else 0

    print(f"\n   📊 {name}")
    print(f"   Accuracy:     {overall_accuracy:.2f}%")
    print(f"   Exact Match:  {exact_accuracy:.2f}%")
    print(f"   WER:          {overall_wer:.2f}%")
    print(f"   CER:          {overall_cer:.2f}%")
    print(f"   Дундаж хурд:  {avg_time:.2f} сек/жишээ")

    del model
    if device == "mps":
        torch.mps.empty_cache()

    return {
        "name":           name,
        "accuracy":       round(overall_accuracy, 2),
        "exact_accuracy": round(exact_accuracy, 2),
        "wer":            round(overall_wer, 2),
        "cer":            round(overall_cer, 2),
        "avg_time":       round(avg_time, 2),
        "samples":        sample_rows,
    }

# ─────────────────────────────────────────
# 3. Excel үр дүн хадгалах
# ─────────────────────────────────────────
def _border():
    s = Side(style="thin", color="CCCCCC")
    return Border(left=s, right=s, top=s, bottom=s)

def save_results_excel(results: list, path: str):
    wb = openpyxl.Workbook()

    ws = wb.active
    ws.title = "Хураангуй"

    ws.merge_cells("A1:G1")
    title_cell = ws["A1"]
    title_cell.value = "🇲🇳 Whisper Монгол Benchmark Үр дүн"
    title_cell.font      = Font(bold=True, size=14, color="FFFFFF")
    title_cell.fill      = PatternFill("solid", fgColor="2F5496")
    title_cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 30

    ws.append(["Загвар", "Accuracy (%)", "Exact Match (%)", "WER (%)", "CER (%)", "Дундаж хурд (сек)", "Үнэлгээ"])
    for cell in ws[2]:
        cell.font      = Font(bold=True, color="FFFFFF")
        cell.fill      = PatternFill("solid", fgColor="4472C4")
        cell.alignment = Alignment(horizontal="center")
        cell.border    = _border()

    best_acc = max(r["accuracy"] for r in results)
    for r in results:
        rating = "🥇 Хамгийн сайн" if r["accuracy"] == best_acc else "📊 Суурь"
        ws.append([r["name"], r["accuracy"], r["exact_accuracy"], r["wer"], r["cer"], r["avg_time"], rating])
        row = ws.max_row
        bg = "E2EFDA" if r["accuracy"] == best_acc else "FFFFFF"
        for col in range(1, 8):
            cell = ws.cell(row, col)
            cell.fill      = PatternFill("solid", fgColor=bg)
            cell.border    = _border()
            cell.alignment = Alignment(horizontal="center" if col > 1 else "left")

    for col, w in zip("ABCDEFG", [35, 14, 16, 12, 12, 20, 18]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A3"

    for r in results:
        ws2 = wb.create_sheet(r["name"][:28])
        ws2.append(["№", "Оролт текст", "Таамаглал", "Accuracy (%)", "WER (%)", "CER (%)", "Хугацаа (с)"])
        for cell in ws2[1]:
            cell.font      = Font(bold=True, color="FFFFFF")
            cell.fill      = PatternFill("solid", fgColor="2F5496")
            cell.alignment = Alignment(horizontal="center")
            cell.border    = _border()

        for row in r["samples"]:
            ws2.append([
                row["№"], row["Оролт текст"], row["Таамаглал"],
                row["Accuracy (%)"], row["WER (%)"], row["CER (%)"], row["Хугацаа (с)"]
            ])
            excel_row = ws2.max_row
            acc_val = row["Accuracy (%)"]
            bg = "E2EFDA" if acc_val >= 80 else ("FFF2CC" if acc_val >= 50 else "FCE4D6")
            for col in range(1, 8):
                cell = ws2.cell(excel_row, col)
                cell.fill      = PatternFill("solid", fgColor=bg)
                cell.border    = _border()
                cell.alignment = Alignment(vertical="top", wrap_text=(col in [2, 3]))

        for col, w in zip("ABCDEFG", [6, 50, 50, 14, 10, 10, 13]):
            ws2.column_dimensions[col].width = w
        ws2.freeze_panes = "A2"

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    wb.save(path)
    print(f"\n📊 Excel хадгалагдлаа: {path}")

# ─────────────────────────────────────────
# ҮНДСЭН АЖИЛЛАГАА
# ─────────────────────────────────────────
def main():
    cfg = CONFIG
    print("🇲🇳 Whisper Монгол Benchmark эхэллээ\n")

    df = load_test_data(cfg["data_dir"], cfg["test_samples"])

    all_results = []
    for model_cfg in cfg["models"]:
        if not os.path.exists(model_cfg["path"]) and "/" not in model_cfg["path"]:
            print(f"⚠️  '{model_cfg['path']}' загвар олдсонгүй — finetune.py эхлээд ажиллуулна уу")
            continue
        result = run_benchmark(model_cfg, df)
        all_results.append(result)

    if not all_results:
        print("❌ Туршиж болох загвар алга")
        return

    print("\n" + "="*50)
    print("📊 НИЙТ ҮР ДҮН")
    print("="*50)
    for r in sorted(all_results, key=lambda x: x["accuracy"], reverse=True):
        print(f"  {r['name']:<40} Accuracy: {r['accuracy']:>6.2f}%  WER: {r['wer']:>6.2f}%  CER: {r['cer']:>6.2f}%  ({r['avg_time']}с/жишээ)")

    save_results_excel(all_results, cfg["output_excel"])
    print("\n✅ Benchmark дууслаа!")

if __name__ == "__main__":
    main()