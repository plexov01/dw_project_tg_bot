import asyncio
import aiohttp
import os
import logging
from dotenv import load_dotenv
from aiogram import Bot, Dispatcher, types, F
from aiogram.types import FSInputFile
from aiogram.filters import Command

# Загружаем переменные из .env
load_dotenv()
API_TOKEN = os.getenv("BOT_TOKEN")
API_URL = os.getenv("API_URL")

logging.basicConfig(level=logging.INFO)
bot = Bot(token=API_TOKEN)
dp = Dispatcher()


def get_progress_bar(percent):
    length = 10
    filled = int(length * percent / 100)
    return f"[{'█' * filled}{'░' * (length - filled)}] {percent}%"


@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    await message.answer("🐬 Пришли мне .wav файл до 20 МБ, и я найду в нем свисты дельфинов.")


@dp.message(F.audio | F.document | F.voice)
async def handle_audio(message: types.Message):
    file_id = message.audio.file_id if message.audio else (
        message.document.file_id if message.document else message.voice.file_id)

    status_msg = await message.answer(f"📥 Загрузка файла в систему...\n{get_progress_bar(10)}")

    try:
        file = await bot.get_file(file_id)
        file_name = f"temp_{file_id}.wav"
        await bot.download_file(file.file_path, file_name)

        await status_msg.edit_text(f"🧠 Нейросеть анализирует аудио...\n{get_progress_bar(50)}")

        # Отправка на API
        async with aiohttp.ClientSession() as session:
            with open(file_name, 'rb') as f:
                data = aiohttp.FormData()
                data.add_field('file', f, filename='input.wav')
                async with session.post(API_URL, data=data) as resp:
                    result = await resp.json()

        detections = result.get("detections", [])

        if not detections:
            await status_msg.edit_text("❌ Свистов не обнаружено.")
        else:
            total = len(detections)
            await status_msg.edit_text(f"✅ Найдено событий: {total}. Начинаю отправку...")

            for i, det in enumerate(detections, 1):
                # Обновляем статус для каждого файла
                percent = 50 + int((i / total) * 50)
                await status_msg.edit_text(f"📤 Отправка фрагмента {i} из {total}...\n{get_progress_bar(percent)}")

                # Отправляем сначала фото, потом аудио
                caption = f"🐬 Событие №{i}\n📍 Время: {det['time']}с\n🎯 Вероятность: {int(det['conf'] * 100)}%"
                await message.answer_photo(FSInputFile(det['image']), caption=caption)
                await message.answer_audio(FSInputFile(det['audio']))

                # Небольшая пауза, чтобы Telegram не забанил за спам
                await asyncio.sleep(0.1)

            await message.answer("🏁 Обработка полностью завершена!")

        if os.path.exists(file_name):
            os.remove(file_name)

    except Exception as e:
        logging.error(f"Ошибка: {e}")
        await message.answer(f"❌ Произошла ошибка: {e}")
    finally:
        # Удаляем сообщение с прогресс-баром в конце, если всё ок
        try:
            await status_msg.delete()
        except:
            pass


async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())