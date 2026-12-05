import csv
import os
import threading
import warnings
import wave
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd

# YAMNet wants 0.975 seconds of mono audio at 16 kHz
SAMPLE_RATE = 16000
WINDOW_SAMPLES = 15600

# Very quiet audio is treated as silence and the model is not run
SILENCE_RMS = 0.004
SILENCE_SCORE = 0.45

# Class numbers from the YAMNet class list
# 20 baby cry, 19 crying/sobbing, 21 whimper
CRY_CLASSES = {20: 1.00, 19: 0.85, 21: 0.50}
# 42 cough. YAMNet does not have a separate baby-cough class
COUGH_CLASSES = {42: 1.00}
# 14 baby laughter, then normal laughter classes
LAUGH_CLASSES = {14: 1.00, 13: 0.90, 15: 0.80, 17: 0.75, 18: 0.70}
SILENCE_CLASS = 494
SPEECH_CLASSES = (0, 1, 2, 3)

# Animal and shout classes often show up when a cry is played on a speaker.
# They should not cancel a real cry score.
CRY_CONFUSERS = set(range(67, 120)) | {4, 7, 8, 9, 10, 11}

MODEL_PATH = Path(__file__).resolve().parent / "models" / "yamnet.tflite"
CLASS_MAP_PATH = Path(__file__).resolve().parent / "yamnet_class_map.csv"

model = None
class_names = None
model_lock = threading.Lock()

COUGH_NOTE = "Cough was detected, but the model cannot tell if it was a baby."
CRY_NOTE = "This sounds like crying, but not specifically a baby cry."
LAUGH_NOTE = "This sounds like laughter, but not specifically a baby laugh."


def load_class_names():
    global class_names
    if class_names is not None:
        return class_names

    with CLASS_MAP_PATH.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    rows.sort(key=lambda row: int(row["index"]))
    class_names = [row["display_name"] for row in rows]
    return class_names


def get_interpreter():
    # TensorFlow is only imported when the model is first used
    global model
    if model is not None:
        return model

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    warnings.filterwarnings("ignore", message=".*tf.lite.Interpreter is deprecated.*")
    interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH))
    interpreter.allocate_tensors()
    model = interpreter
    return model


def rms(audio):
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio))))


def resample(audio, from_rate, to_rate):
    if from_rate == to_rate or audio.size == 0:
        return audio.astype(np.float32)

    new_length = int(round(audio.size * float(to_rate) / float(from_rate)))
    if new_length <= 0:
        return np.zeros(0, dtype=np.float32)

    old_x = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    new_x = np.linspace(0.0, 1.0, num=new_length, endpoint=False)
    return np.interp(new_x, old_x, audio).astype(np.float32)


def prepare_waveform(samples, sample_rate):
    # Make the audio mono, between -1 and 1, at 16 kHz
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    audio = np.nan_to_num(audio).reshape(-1)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0

    # Some WAV readers leave the samples as large integers
    if peak > 1.5:
        if peak > 32768:
            audio = audio / 2147483648.0
        else:
            audio = audio / 32768.0

    if int(sample_rate) != SAMPLE_RATE:
        audio = resample(audio, int(sample_rate), SAMPLE_RATE)

    return np.clip(audio, -1.0, 1.0).astype(np.float32)


def load_wav(path):
    with wave.open(str(path), "rb") as file:
        channels = file.getnchannels()
        width = file.getsampwidth()
        rate = file.getframerate()
        raw = file.readframes(file.getnframes())

    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError("This WAV file is not 8, 16, or 32 bit.")

    if channels > 1:
        usable = samples.size - (samples.size % channels)
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)

    return samples.astype(np.float32), rate


def score_output(interpreter):
    outputs = interpreter.get_output_details()
    for output in outputs:
        if 521 in list(output.get("shape", [])):
            return output
    return outputs[-1]


def to_float_scores(values, output):
    array = np.array(values)
    if array.dtype == np.float32 or array.dtype == np.float64:
        return array.astype(np.float32).reshape(-1)

    scale, zero_point = output.get("quantization", (0.0, 0))
    if scale:
        array = (array.astype(np.float32) - zero_point) * scale
    return array.astype(np.float32).reshape(-1)


def frame_starts(total, window):
    if total <= window:
        return [0]

    hop = window // 2
    starts = list(range(0, total - window + 1, hop))
    # A long file does not need every window. 12 is enough.
    if len(starts) > 12:
        picked = np.linspace(0, len(starts) - 1, 12, dtype=int)
        starts = [starts[i] for i in picked]
    return starts


def score_matrix(waveform):
    # Run the model on short pieces and keep every class score
    interpreter = get_interpreter()
    input_info = interpreter.get_input_details()[0]
    output_info = score_output(interpreter)
    shape = list(input_info["shape"])
    window = int(shape[-1]) if shape and int(shape[-1]) > 1 else WINDOW_SAMPLES

    if waveform.size < window:
        padded = np.zeros(window, dtype=np.float32)
        padded[: waveform.size] = waveform
        frames = [padded]
    else:
        frames = [waveform[start:start + window] for start in frame_starts(waveform.size, window)]

    all_scores = []
    with model_lock:
        for frame in frames:
            tensor = np.array(frame, dtype=input_info["dtype"])
            if len(shape) == 2:
                tensor = tensor.reshape(1, window)
            interpreter.set_tensor(input_info["index"], tensor)
            interpreter.invoke()
            raw = interpreter.get_tensor(output_info["index"])
            all_scores.append(to_float_scores(raw, output_info))

    return np.vstack(all_scores)


def best_group_score(scores, class_weights):
    best = 0.0
    for index, weight in class_weights.items():
        value = float(scores[index]) * weight
        if value > best:
            best = value
    return best


def group_scores(scores):
    used = set(CRY_CLASSES) | set(COUGH_CLASSES) | set(LAUGH_CLASSES) | {SILENCE_CLASS}
    used.update(SPEECH_CLASSES)
    used.update(CRY_CONFUSERS)

    other = 0.0
    for index in range(scores.size):
        if index not in used and float(scores[index]) > other:
            other = float(scores[index])

    speech = 0.0
    for index in SPEECH_CLASSES:
        if float(scores[index]) > speech:
            speech = float(scores[index])

    return {
        "crying": best_group_score(scores, CRY_CLASSES),
        "coughing": best_group_score(scores, COUGH_CLASSES),
        "laughing": best_group_score(scores, LAUGH_CLASSES),
        "silence": float(scores[SILENCE_CLASS]),
        "speech": speech,
        "other": other,
    }


def make_result(event, confidence, level, crying, top_class, groups, baby_specific, note):
    return {
        "status": event,
        "event": event,
        "crying": bool(crying),
        "confidence": round(float(confidence), 4),
        "rms": round(float(level), 4),
        "top_class": top_class,
        "baby_specific": baby_specific,
        "limitation": note,
        "group_scores": {key: round(float(value), 4) for key, value in groups.items()},
    }


def decide(max_scores, mean_scores, level):
    # Pick crying, coughing, or laughing. Anything else is not crying.
    names = load_class_names()
    groups = group_scores(max_scores)
    groups["silence"] = float(mean_scores[SILENCE_CLASS])

    top_index = int(np.argmax(max_scores))
    top_class = names[top_index] if top_index < len(names) else str(top_index)

    if level < SILENCE_RMS:
        return make_result("SILENCE", 0.99, level, False, "Silence", groups, None, None)

    # Look at the strongest classes and keep a cry, cough, or laugh if one is there
    best_event = None
    best_score = 0.0
    best_name = top_class
    ranked = [int(index) for index in np.argsort(max_scores)[-12:]]

    for index in ranked:
        score = float(max_scores[index])
        if score < 0.06:
            continue
        if index in CRY_CLASSES:
            event = "BABY CRYING"
            score = max(score, groups["crying"])
        elif index in COUGH_CLASSES:
            event = "BABY COUGHING"
            score = max(score, groups["coughing"])
        elif index in LAUGH_CLASSES:
            event = "BABY LAUGHING"
            score = max(score, groups["laughing"])
        else:
            continue

        if score > best_score:
            best_event = event
            best_score = score
            best_name = names[index]

    # Also check the grouped scores, in case the class was just outside the top 12
    options = [
        ("BABY CRYING", groups["crying"]),
        ("BABY COUGHING", groups["coughing"]),
        ("BABY LAUGHING", groups["laughing"]),
    ]
    options.sort(key=lambda item: item[1], reverse=True)
    if options[0][1] >= 0.10 and options[0][1] >= options[1][1] + 0.02:
        if best_event is None or options[0][1] > best_score:
            best_event = options[0][0]
            best_score = options[0][1]

    if best_event is None:
        if groups["silence"] >= SILENCE_SCORE and groups["silence"] >= max(groups["speech"], groups["other"]):
            event = "SILENCE"
        else:
            event = "OTHER SOUND"
        return make_result(event, max(groups["speech"], groups["other"], groups["silence"]), level, False, top_class, groups, None, None)

    # Normal speech can block a weak match
    if groups["speech"] > best_score * 1.6 and best_score < 0.15:
        return make_result("OTHER SOUND", groups["speech"], level, False, top_class, groups, None, None)

    baby_specific = None
    note = None
    if best_event == "BABY COUGHING":
        baby_specific = False
        note = COUGH_NOTE
        best_name = "Cough"
    elif best_event == "BABY CRYING":
        baby_specific = float(max_scores[20]) >= 0.08
        if not baby_specific:
            note = CRY_NOTE
        cry_index = max(CRY_CLASSES, key=lambda index: float(max_scores[index]) * CRY_CLASSES[index])
        best_name = names[cry_index]
    elif best_event == "BABY LAUGHING":
        baby_specific = float(max_scores[14]) >= 0.08
        if not baby_specific:
            note = LAUGH_NOTE
        laugh_index = max(LAUGH_CLASSES, key=lambda index: float(max_scores[index]) * LAUGH_CLASSES[index])
        best_name = names[laugh_index]

    return make_result(best_event, best_score, level, best_event == "BABY CRYING", best_name, groups, baby_specific, note)


def detect_audio(samples, sample_rate):
    waveform = prepare_waveform(samples, sample_rate)
    level = rms(waveform)

    if level < SILENCE_RMS:
        empty = np.zeros(521, dtype=np.float32)
        empty[SILENCE_CLASS] = 1.0
        return decide(empty, empty, level)

    matrix = score_matrix(waveform)
    return decide(np.max(matrix, axis=0), np.mean(matrix, axis=0), level)


def classify_file(path):
    samples, sample_rate = load_wav(path)
    result = detect_audio(samples, sample_rate)
    result["file"] = Path(path).name
    return result


def to_mono(indata):
    audio = np.asarray(indata, dtype=np.float32)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    return np.ascontiguousarray(audio.reshape(-1))


class AudioBuffer:
    # Keeps the latest few seconds from one audio device
    def __init__(self):
        self.parts = deque()
        self.count = 0
        self.rate = SAMPLE_RATE
        self.lock = threading.Lock()

    def push(self, samples, sample_rate):
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        with self.lock:
            self.rate = int(sample_rate)
            self.parts.append(samples)
            self.count += int(samples.size)
            limit = self.rate * 3
            while self.count > limit and self.parts:
                removed = self.parts.popleft()
                self.count -= int(removed.size)

    def latest(self, seconds=1.0):
        with self.lock:
            if self.count == 0:
                return None, self.rate
            need = max(1, int(self.rate * seconds))
            chosen = []
            total = 0
            for part in reversed(self.parts):
                chosen.append(part)
                total += int(part.size)
                if total >= need:
                    break
            audio = np.concatenate(list(reversed(chosen)))
            if audio.size > need:
                audio = audio[-need:]
            return audio, self.rate


def speaker_devices():
    # The laptop mic often removes sound played by the laptop itself.
    # Stereo Mix, or the speaker capture pin, can still hear it.
    devices = list(sd.query_devices())
    hostapis = list(sd.query_hostapis())
    found = []

    for index, info in enumerate(devices):
        if int(info.get("max_input_channels") or 0) < 1:
            continue
        name = str(info.get("name") or "").lower()
        if "microphone" in name:
            continue

        host = ""
        host_index = info.get("hostapi")
        if host_index is not None and int(host_index) < len(hostapis):
            host = str(hostapis[int(host_index)].get("name") or "").lower()

        if "stereo mix" in name or "wave out" in name or "loopback" in name:
            rank = 0
        elif "wdm-ks" in host and "output" in name:
            rank = 1
        else:
            continue

        rate = int(round(float(info.get("default_samplerate") or 48000)))
        channels = 2 if int(info.get("max_input_channels") or 1) >= 2 else 1
        found.append((rank, index, rate, channels))

    found.sort()
    return [(index, rate, channels) for rank, index, rate, channels in found]


def mic_error_message(exc):
    text = str(exc).lower()
    if "no default" in text or "no input" in text or "invalid device" in text:
        return "No microphone was found."
    if "denied" in text or "busy" in text or "access" in text:
        return "The microphone is busy or permission was denied."
    return "Microphone error: " + str(exc)


class SoundMonitor:
    def __init__(self):
        self.thread = None
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.mic_stream = None
        self.speaker_stream = None
        self.held = None
        self.hold_left = 0
        self.state = self.empty_state()

    def empty_state(self, error=None):
        return {
            "status": "NOT MONITORING",
            "event": "NOT MONITORING",
            "crying": False,
            "confidence": 0.0,
            "rms": 0.0,
            "top_class": None,
            "baby_specific": None,
            "limitation": None,
            "group_scores": {},
            "microphone_active": False,
            "microphone_error": error,
            "audio_source": None,
        }

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def save(self, state):
        with self.lock:
            self.state = dict(state)

    def hold_result(self, result):
        # Keep a cry, cough, or laugh on screen for a few checks
        event = result.get("event")
        if event in ("BABY CRYING", "BABY COUGHING", "BABY LAUGHING"):
            self.held = dict(result)
            self.hold_left = 3
            return result
        if self.hold_left > 0 and self.held is not None:
            self.hold_left -= 1
            held = dict(self.held)
            held["rms"] = result.get("rms", held.get("rms"))
            return held
        return result

    def start(self):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                return True, "Already listening."
            try:
                sd.query_devices(kind="input")
            except Exception as exc:
                message = mic_error_message(exc)
                self.state = self.empty_state(message)
                return False, message

            self.stop_event.clear()
            self.held = None
            self.hold_left = 0
            self.state = self.empty_state()
            self.state["status"] = "STARTING"
            self.state["event"] = "STARTING"
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()
        return True, "Starting microphone."

    def close_stream(self, stream):
        if stream is None:
            return
        try:
            stream.abort()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass

    def stop(self):
        self.stop_event.set()
        self.close_stream(self.mic_stream)
        self.close_stream(self.speaker_stream)
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=5)
        self.mic_stream = None
        self.speaker_stream = None
        self.held = None
        self.hold_left = 0
        self.save(self.empty_state())
        return True, "Microphone stopped."

    def run(self):
        mic_buffer = AudioBuffer()
        speaker_buffer = AudioBuffer()

        try:
            get_interpreter()
            load_class_names()

            mic_info = sd.query_devices(kind="input")
            mic_rate = int(mic_info.get("default_samplerate") or SAMPLE_RATE)

            def on_mic(indata, frames, time_info, status):
                mic_buffer.push(to_mono(indata), mic_rate)

            self.mic_stream = sd.InputStream(samplerate=mic_rate, channels=1, dtype="float32", callback=on_mic)
            self.mic_stream.start()

            for device, rate, channels in speaker_devices():
                def on_speaker(indata, frames, time_info, status, sample_rate=rate):
                    audio = np.array(indata, dtype=np.float32, copy=True)
                    if audio.ndim == 2:
                        audio = audio.mean(axis=1)
                    speaker_buffer.push(audio, sample_rate)

                try:
                    self.speaker_stream = sd.InputStream(
                        device=device,
                        samplerate=rate,
                        channels=channels,
                        dtype="float32",
                        latency=1.0,
                        callback=on_speaker,
                    )
                    self.speaker_stream.start()
                    break
                except Exception:
                    self.speaker_stream = None

            current = self.snapshot()
            current["microphone_active"] = True
            current["microphone_error"] = None
            self.save(current)

            while not self.stop_event.is_set():
                self.stop_event.wait(0.6)
                if self.stop_event.is_set():
                    break

                mic_audio, mic_rate_now = mic_buffer.latest(1.0)
                speaker_audio, speaker_rate = speaker_buffer.latest(1.0)
                mic_level = rms(mic_audio) if mic_audio is not None else 0.0
                speaker_level = rms(speaker_audio) if speaker_audio is not None else 0.0

                if self.speaker_stream is not None and not self.speaker_stream.active:
                    try:
                        self.speaker_stream.start()
                    except Exception:
                        self.speaker_stream = None

                # If the laptop is playing a sound, use that instead of the mic
                if speaker_audio is not None and speaker_level >= 0.008 and speaker_level >= mic_level:
                    samples, rate, source = speaker_audio, speaker_rate, "speaker playback"
                elif mic_audio is not None:
                    samples, rate, source = mic_audio, mic_rate_now, "microphone"
                else:
                    continue

                result = self.hold_result(detect_audio(samples, rate))
                result["microphone_active"] = True
                result["microphone_error"] = None
                result["audio_source"] = source
                self.save(result)

        except Exception as exc:
            if not self.stop_event.is_set():
                self.save(self.empty_state(mic_error_message(exc)))
        finally:
            self.close_stream(self.mic_stream)
            self.close_stream(self.speaker_stream)
            self.mic_stream = None
            self.speaker_stream = None
            if self.stop_event.is_set():
                self.save(self.empty_state())


# Used by the file test when it checks that the microphone can start and stop.
audio_monitor = SoundMonitor()


def public_status(state=None):
    state = state or audio_monitor.snapshot()
    return {
        "crying": bool(state.get("crying")),
        "audio_event": state.get("event", "NOT MONITORING"),
        "audio_confidence": state.get("confidence", 0.0),
        "microphone_active": bool(state.get("microphone_active")),
        "microphone_error": state.get("microphone_error"),
        "rms": state.get("rms", 0.0),
        "status": state.get("status", "NOT MONITORING"),
        "top_class": state.get("top_class"),
        "baby_specific": state.get("baby_specific"),
        "limitation": state.get("limitation"),
        "audio_source": state.get("audio_source"),
    }
