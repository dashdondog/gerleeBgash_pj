"""
============================================================
 MP4 → Монгол транскрипц систем
 Гаралт: Excel (.xlsx) + Google Sheets
 Speaker: Багш / Суралцагч ялгах
 Файл: app.py
============================================================

Суулгах:
    pip install openai-whisper pyannote.audio openpyxl
    pip install google-auth google-auth-oauthlib google-api-python-client
    brew install ffmpeg
"""

import os
import subprocess
import torch
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from pyannote.audio import Pipeline

# ─────────────────────────────────────────
# ТОХИРГОО — эндээ өөрийн утгыг оруулна
# ─────────────────────────────────────────
CONFIG = {
    "video_path":       "/Users/dashdondoggansaikhan/Downloads/RL-Audio-2.MP3",       # Оролтын видео
    "output_excel":     "output/transcript.xlsx",
    "hf_token":         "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",      # HuggingFace token
    "whisper_model":    "whisper-mn-finetuned",     # ← Fine-tuned загвар
    "language":         "mn",
    "google_sheet_id":  "",
    "credentials_json": "credentials.json",
}


# ══════════════════════════════════════════════════════════
# 1. MP4 → WAV
# ══════════════════════════════════════════════════════════
def extract_audio(video_path: str, out_path: str = "temp_audio.wav") -> str:
    print("🎬 Аудио гаргаж байна...")
    subprocess.run([
        "ffmpeg", "-i", video_path,
        "-ar", "16000",
        "-ac", "1",
        "-vn",
        out_path, "-y"
    ])
    print(f"   ✅ Аудио: {out_path}")
    return out_path


# ══════════════════════════════════════════════════════════
# 2. Whisper — Монгол транскрипц
# ══════════════════════════════════════════════════════════
def transcribe_audio(audio_path: str, model_name: str = "whisper-mn-finetuned", language: str = "mn"):
    print(f"🗣️  Whisper транскрипц хийж байна ({model_name})...")

    model_path = model_name

    # Fine-tuned загвар байгааг шалгах
    if os.path.exists(model_path):
        # Fine-tuned загвар — transformers ашиглах
        from transformers import WhisperProcessor, WhisperForConditionalGeneration
        import librosa
        import numpy as np

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        processor = WhisperProcessor.from_pretrained(model_path)
        model = WhisperForConditionalGeneration.from_pretrained(model_path).to(device)
        model.eval()

        # Аудио уншиж chunk болгох (30 секунд)
        audio, sr = librosa.load(audio_path, sr=16000)
        chunk_size = 30 * sr
        segments = []
        start = 0

        while start < len(audio):
            chunk = audio[start:start + chunk_size]
            inputs = processor(chunk, sampling_rate=16000, return_tensors="pt").input_features.to(device)
            with torch.no_grad():
                pred_ids = model.generate(
                    inputs,
                    language=language,
                    task="transcribe",
                    max_new_tokens=225,
                )
            text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
            seg_start = start / sr
            seg_end   = min((start + chunk_size) / sr, len(audio) / sr)
            if text:
                segments.append({
                    "start": round(seg_start, 1),
                    "end":   round(seg_end, 1),
                    "text":  text
                })
            start += chunk_size

        print(f"   ✅ {len(segments)} сегмент транскрипц дууслаа")
        return segments

    else:
        # Whisper стандарт загвар
        import whisper
        model = whisper.load_model(model_name)
        result = model.transcribe(
            audio_path,
            language=language,
            verbose=False,
            temperature=0.0,
            beam_size=5,
            best_of=5,
            condition_on_previous_text=True,
            initial_prompt="Монгол хэлний их сургуулийн хичээлийн бичлэг. Багш суралцагч хоёр ярилцаж байна.",
        )
        print(f"   ✅ {len(result['segments'])} сегмент транскрипц дууслаа")
        return result["segments"]


# ══════════════════════════════════════════════════════════
# 3. Speaker Diarization — Багш/Суралцагч ялгах
# ══════════════════════════════════════════════════════════
def diarize_audio(audio_path: str, hf_token: str) -> list:
    print("👥 Speaker ялгаж байна...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=hf_token
    )
    diarization = pipeline(audio_path)
    speakers = []
    # pyannote 4.x — speaker_diarization attribute
    for segment, _, speaker in diarization.speaker_diarization.itertracks(yield_label=True):
        speakers.append({
            "start":   segment.start,
            "end":     segment.end,
            "speaker": speaker
        })
    print(f"   ✅ {len(set(s['speaker'] for s in speakers))} speaker илрүүллээ")
    return speakers


def label_speakers(speakers: list) -> dict:
    """Хамгийн их ярьсан = Багш, хоёр дахь = Суралцагч"""
    duration = {}
    for sp in speakers:
        key = sp["speaker"]
        duration[key] = duration.get(key, 0) + (sp["end"] - sp["start"])
    sorted_sp = sorted(duration, key=duration.get, reverse=True)
    labels = {}
    for i, sp in enumerate(sorted_sp):
        if i == 0:
            labels[sp] = "🧑‍🏫 Багш"
        elif i == 1:
            labels[sp] = "🎓 Суралцагч"
        else:
            labels[sp] = f"👤 Хүн {i+1}"
    return labels


# ══════════════════════════════════════════════════════════
# 4. Нэгтгэх
# ══════════════════════════════════════════════════════════
def merge_transcript(segments: list, speakers: list) -> list:
    labels = label_speakers(speakers)
    rows = []
    for seg in segments:
        seg_start = seg["start"]
        seg_end   = seg["end"]
        best, best_overlap = "Тодорхойгүй", 0.0
        for sp in speakers:
            overlap = min(seg_end, sp["end"]) - max(seg_start, sp["start"])
            if overlap > best_overlap:
                best_overlap = overlap
                best = sp["speaker"]
        rows.append({
            "start":   round(seg_start, 1),
            "end":     round(seg_end, 1),
            "speaker": labels.get(best, "Тодорхойгүй"),
            "text":    seg["text"].strip()
        })
    return rows


# ══════════════════════════════════════════════════════════
# 5. Excel гаралт
# ══════════════════════════════════════════════════════════
def _border():
    s = Side(style="thin", color="CCCCCC")
    return Border(left=s, right=s, top=s, bottom=s)

def save_excel(rows: list, path: str):
    print("📊 Excel файл үүсгэж байна...")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Транскрипц"

    # Толгой мөр
    headers = ["Эхлэх (сек)", "Дуусах (сек)", "Хэн", "Текст"]
    ws.append(headers)
    for cell in ws[1]:
        cell.font      = Font(bold=True, color="FFFFFF", size=11)
        cell.fill      = PatternFill("solid", fgColor="2F5496")
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border    = _border()
    ws.row_dimensions[1].height = 22

    # Өгөгдөл мөрүүд
    for row in rows:
        ws.append([row["start"], row["end"], row["speaker"], row["text"]])
        excel_row = ws.max_row
        if "Багш" in row["speaker"]:
            bg = "DDEEFF"
        elif "Суралцагч" in row["speaker"]:
            bg = "EEFFDD"
        else:
            bg = "FFFFFF"
        fill = PatternFill("solid", fgColor=bg)
        for col in range(1, 5):
            cell = ws.cell(excel_row, col)
            cell.fill      = fill
            cell.border    = _border()
            cell.alignment = Alignment(vertical="top", wrap_text=(col == 4))

    # Багана өргөн
    for col, w in zip("ABCD", [13, 13, 18, 90]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"

    # Хураангуй sheet
    ws2 = wb.create_sheet("Хураангуй")
    total_sec = rows[-1]["end"] if rows else 0
    summary = [
        ["Үзүүлэлт", "Утга"],
        ["Нийт сегмент", len(rows)],
        ["Багшийн ярих тоо", sum(1 for r in rows if "Багш" in r["speaker"])],
        ["Суралцагчийн ярих тоо", sum(1 for r in rows if "Суралцагч" in r["speaker"])],
        ["Нийт хугацаа (сек)", total_sec],
        ["Нийт хугацаа (мин)", round(total_sec / 60, 1)],
    ]
    for row in summary:
        ws2.append(row)
    for row in ws2.iter_rows():
        for cell in row:
            cell.border = _border()
    ws2.column_dimensions["A"].width = 30
    ws2.column_dimensions["B"].width = 20

    wb.save(path)
    print(f"   ✅ Excel хадгалагдлаа: {path}")


# ══════════════════════════════════════════════════════════
# 6. Google Sheets гаралт
# ══════════════════════════════════════════════════════════
def save_google_sheets(rows: list, sheet_id: str, credentials_json: str) -> str:
    print("📋 Google Sheets-т байршуулж байна...")
    try:
        from google.oauth2 import service_account
        from googleapiclient.discovery import build

        SCOPES = [
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive"
        ]
        creds  = service_account.Credentials.from_service_account_file(credentials_json, scopes=SCOPES)
        sheets = build("sheets", "v4", credentials=creds)

        if not sheet_id:
            spreadsheet = sheets.spreadsheets().create(body={
                "properties": {"title": "Хичээлийн транскрипц"},
                "sheets": [
                    {"properties": {"title": "Транскрипц"}},
                    {"properties": {"title": "Хураангуй"}},
                ]
            }).execute()
            sheet_id = spreadsheet["spreadsheetId"]

        header   = [["Эхлэх (сек)", "Дуусах (сек)", "Хэн", "Текст"]]
        data     = [[r["start"], r["end"], r["speaker"], r["text"]] for r in rows]
        sheets.spreadsheets().values().update(
            spreadsheetId=sheet_id,
            range="Транскрипц!A1",
            valueInputOption="USER_ENTERED",
            body={"values": header + data}
        ).execute()

        url = f"https://docs.google.com/spreadsheets/d/{sheet_id}"
        print(f"   ✅ Google Sheets: {url}")
        return url

    except ImportError:
        print("   ⚠️  pip install google-auth google-auth-oauthlib google-api-python-client")
        return ""
    except Exception as e:
        print(f"   ❌ Алдаа: {e}")
        return ""


# ══════════════════════════════════════════════════════════
# ҮНДСЭН АЖИЛЛАГАА
# ══════════════════════════════════════════════════════════
def main():
    cfg = CONFIG

    # 1. Аудио гаргах
    audio_path = extract_audio(cfg["video_path"])

    # 2. Транскрипц
    segments = transcribe_audio(audio_path, cfg["whisper_model"], cfg["language"])

    # 3. Speaker ялгах
    speakers = diarize_audio(audio_path, cfg["hf_token"])

    # 4. Нэгтгэх
    rows = merge_transcript(segments, speakers)

    # 5. Excel хадгалах
    save_excel(rows, cfg["output_excel"])

    # 6. Google Sheets (credentials байвал)
    if os.path.exists(cfg["credentials_json"]):
        url = save_google_sheets(rows, cfg["google_sheet_id"], cfg["credentials_json"])
        if url:
            print(f"\n🌐 Google Sheets: {url}")

    # 7. Түр файл устгах
    if os.path.exists(audio_path):
        os.remove(audio_path)

    print("\n🎉 Дууслаа! 'output/' хавтаснаас харна уу.")

if __name__ == "__main__":
    main()
