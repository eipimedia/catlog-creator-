# CPU image (composite mode). For GPU, switch base to a CUDA runtime image,
# uncomment the torch/diffusers lines in requirements.txt, and add your weights.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 9000
# composite mode boots with no weights; remove TRYON_MOCK once the GPU model is wired
ENV TRYON_MOCK=1
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9000"]
