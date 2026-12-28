"""Non-destructive review markers; no text is inserted or deleted."""
import re
from pathlib import Path

import numpy as np

from core.errors import JobCancelledError
from core.media import load_wav_16k_float32


def _has_speech(session, audio, cancel):
    state = np.zeros((2, 1, 128), np.float32)
    context = np.zeros(64, np.float32)
    voiced = 0
    for k in range(0, len(audio) - 511, 512):
        if cancel is not None and cancel.is_set():
            raise JobCancelledError("任务已取消")
        frame = audio[k:k + 512]
        prob, state = session.run(None, {
            "input": np.r_[context, frame][None, :], "state": state, "sr": np.array(16000, np.int64),
        })
        context = frame[-64:]
        if prob.item() >= .35:
            voiced += 512
            if voiced >= 5 * 16000:
                return True
    return False


def review_ranges(rows, duration, wav, models, cancel=None):
    markers = []
    cursor = 0.
    session = None
    previous, streak, first = "", 0, 0.
    model = Path(models) / "silero_vad_16k_op15.onnx"
    for row in [*sorted(rows, key=lambda s: s["start"]), dict(start=duration, end=duration, text="")]:
        a, b = float(row["start"]), float(row["end"])
        if a - cursor >= 20 and model.is_file():
            if session is None:
                import onnxruntime as ort
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
            for pos in range(round(cursor * 16000), round(a * 16000), 16000 * 120):
                audio = load_wav_16k_float32(wav, start_frame=pos, end_frame=min(pos+16000*120, round(a*16000)))
                if _has_speech(session, audio, cancel):
                    markers.append(dict(start=cursor, end=a, reason="长空档检测到疑似人声"))
                    break
        text = re.sub(r"[\W_]", "", row["text"])
        if text and text == previous and a - cursor <= 3:
            streak += 1
        else:
            previous, streak, first = text, 1, a
        if streak == 4:
            markers.append(dict(start=first, end=b, reason="连续多条相同字幕"))
        if text and b > a:
            if b-a >= 20 and len(text) <= 5:
                markers.append(dict(start=a, end=b, reason="短词时间戳异常长"))
            if re.search(r"(.{2,12})\1{3,}|(.)\2{7,}", text):
                markers.append(dict(start=a, end=b, reason="重复短语"))
        cursor = max(cursor, b)
    return sorted(markers, key=lambda x: x["start"])


def review_text(items):
    def stamp(t):
        seconds = int(t)
        return f"{seconds//3600:02}:{seconds//60%60:02}:{seconds%60:02}"
    return "\n".join(f'{stamp(r["start"])} – {stamp(r["end"])}  {r["reason"]}' for r in items)
