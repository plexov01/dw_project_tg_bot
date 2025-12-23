import torch
import torch.nn as nn
import librosa
import numpy as np
import matplotlib.pyplot as plt
import os
import soundfile as sf
from torchvision.models import resnet18


class DolphinDetector:
    def __init__(self, model_path, device="cpu"):
        self.device = torch.device(device)
        self.model = self._load_model(model_path)
        self.n_mels = 128
        self.fmax = 48000
        self.win_sec = 2.0
        self.step_sec = 0.5
        self.threshold = 0.85

    def _load_model(self, path):
        model = resnet18()
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load(path, map_location=self.device))
        model.to(self.device).eval()
        return model

    def preprocess(self, y, sr):
        current_fmax = min(self.fmax, sr // 2)
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=self.n_mels, fmax=current_fmax)
        S_dB = librosa.power_to_db(S, ref=np.max)
        S_norm = (S_dB - S_dB.min()) / (S_dB.max() - S_dB.min() + 1e-6)
        return S_norm

    def process(self, input_wav, output_dir):
        os.makedirs(output_dir, exist_ok=True)

        # Получаем инфо о файле без полной загрузки
        info = sf.info(input_wav)
        sr = info.samplerate
        duration = info.duration

        # Если файл короче 2 секунд, загружаем его и дополняем тишиной
        if duration < self.win_sec:
            y, _ = librosa.load(input_wav, sr=sr)
            # Дополня.ем нулями до 2 секунд
            y = librosa.util.fix_length(y, size=int(self.win_sec * sr))
        else:
            y, _ = librosa.load(input_wav, sr=sr)

        hop_length = int(self.step_sec * sr)
        frame_length = int(self.win_sec * sr)

        raw_detections = []

        # Скользящее окно (твой оригинальный алгоритм)
        for start_sample in range(0, len(y) - frame_length + 1, hop_length):
            y_block = y[start_sample: start_sample + frame_length]

            spec = self.preprocess(y_block, sr)
            input_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)

            with torch.no_grad():
                outputs = self.model(input_tensor)
                probs = torch.softmax(outputs, dim=1)
                conf = probs[0][1].item()

            if conf > self.threshold:
                raw_detections.append((start_sample / sr, conf))

        # Группировка близких детекций (чтобы не спамить одним и тем же свистом)
        final_events = self.merge_detections(raw_detections)

        # Сортируем по времени появления
        final_events.sort(key=lambda x: x[0])

        results = []
        for idx, (timestamp, conf) in enumerate(final_events):
            # Вырезаем фрагмент для пользователя
            start_p = int(timestamp * sr)
            end_p = start_p + frame_length
            segment = y[start_p:end_p]

            audio_path = os.path.join(output_dir, f"event_{idx}.wav")
            image_path = os.path.join(output_dir, f"event_{idx}.png")

            sf.write(audio_path, segment, sr)

            # Генерация спектрограммы для картинки
            plt.figure(figsize=(10, 4))
            spec_vis = self.preprocess(segment, sr)
            plt.imshow(spec_vis, aspect='auto', origin='lower', cmap='magma',
                       extent=[timestamp, timestamp + self.win_sec, 0, self.fmax / 1000])
            plt.title(f"Detection at {timestamp:.2f}s | Confidence: {conf:.2f}")
            plt.xlabel("Time (s)")
            plt.ylabel("kHz")
            plt.savefig(image_path)
            plt.close()

            results.append({
                "time": round(timestamp, 2),
                "conf": round(conf, 2),
                "audio": audio_path,
                "image": image_path
            })

        return results

    def merge_detections(self, detections, tolerance=1.5):
        if not detections: return []
        detections.sort()
        merged = []
        current_start, current_max_conf = detections[0]

        for i in range(1, len(detections)):
            time, conf = detections[i]
            if time - (current_start + self.win_sec) < tolerance:
                current_max_conf = max(current_max_conf, conf)
            else:
                merged.append((current_start, current_max_conf))
                current_start, current_max_conf = time, conf
        merged.append((current_start, current_max_conf))
        return merged