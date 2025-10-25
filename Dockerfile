FROM python:3.11-slim

# Установка системных зависимостей
RUN apt-get update && apt-get install -y \
    libzbar0 \
    libzbar-dev \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    libglib2.0-0 \
    libgtk-3-0 \
    libgstreamer1.0-0 \
    libgstreamer-plugins-base1.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Создание рабочей директории
WORKDIR /app

# Копирование файлов зависимостей
COPY requirements.txt .

# Установка Python зависимостей
RUN pip install --no-cache-dir -r requirements.txt

# Копирование исходного кода
COPY . .

# Создание директорий для входных и выходных данных
RUN mkdir -p /app/data /app/output /app/annotated_images

# Установка переменных окружения
ENV PYTHONUNBUFFERED=1

# Команда по умолчанию
CMD ["python", "barcode_detector.py", "--input", "data", "--output", "output/results.json", "--save-segments", "--segments-dir", "output"]
