from fastapi import FastAPI, UploadFile, File
import shutil
import os
import uuid
from model_service import DolphinDetector

app = FastAPI()
# Укажи правильный путь к модели!
detector = DolphinDetector(model_path="models/dolphin_resnet18.pth")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    job_id = str(uuid.uuid4())
    job_dir = f"temp_data/{job_id}"
    os.makedirs(job_dir, exist_ok=True)

    input_path = os.path.join(job_dir, "input.wav")
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Запускаем инференс
    detections = detector.process(input_path, job_dir)

    return {"job_id": job_id, "detections": detections}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)