import torch
import time
import os
import psutil
import numpy as np
from model_service import DolphinDetector

# ==========================================
# НАСТРОЙКИ
# ==========================================
MODEL_PATH = "models/dolphin_resnet18.pth"
# Принудительно используем CPU для замера системной памяти
DEVICE = "cpu"
BATCH_SIZES = [1, 4, 16, 32, 64]
ITERATIONS = 30


def get_current_memory():
    """Возвращает потребление памяти текущим процессом в МБ."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def run_ram_benchmark():
    print(f"--- Запуск точного бенчмарка RAM на CPU ---")

    # Фиксируем память ДО загрузки модели
    mem_before_model = get_current_memory()

    detector = DolphinDetector(MODEL_PATH, device=DEVICE)
    model = detector.model
    model.eval()

    # Фиксируем память ПОСЛЕ загрузки модели
    mem_after_model = get_current_memory()
    model_weight_mem = mem_after_model - mem_before_model

    print(f"Вес модели в ОЗУ: {model_weight_mem:.2f} MB")
    print(f"{'Batch Size':<12} | {'Time (ms)':<12} | {'Total RAM (MB)':<15} | {'Delta RAM (MB)':<15}")
    print("-" * 65)

    input_shape = (1, 128, 173)

    for batch_size in BATCH_SIZES:
        batch = torch.randn(batch_size, *input_shape)

        # Разогрев
        with torch.no_grad():
            for _ in range(5):
                _ = model(batch)

        # Замер времени и памяти
        start_mem = get_current_memory()
        start_time = time.perf_counter()

        with torch.no_grad():
            for _ in range(ITERATIONS):
                _ = model(batch)

        end_time = time.perf_counter()
        end_mem = get_current_memory()

        avg_time = (end_time - start_time) / ITERATIONS * 1000
        # Вычисляем, сколько памяти добавилось именно из-за размера батча
        delta_mem = end_mem - mem_after_model

        print(f"{batch_size:<12} | {avg_time / batch_size:<12.2f} | {end_mem:<15.2f} | {max(0, delta_mem):<15.2f}")


if __name__ == "__main__":
    # Если psutil не установлен, раскомментируйте строку ниже:
    # os.system('pip install psutil')
    run_ram_benchmark()