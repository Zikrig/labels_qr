# Интегрированный детектор штрих-кодов и QR-кодов

Python система для детекции, сегментации и распознавания штрих-кодов и QR-кодов на изображениях.

## 🚀 Возможности

- ✅ **Детекция кодов** - поиск областей с кодами на изображениях
- ✅ **Сегментация** - вырезание найденных областей
- ✅ **Распознавание** - определение типа кода и извлечение данных
- ✅ **Поддержка типов** - EAN-13, CODE128, QR-коды и другие
- ✅ **Фильтрация мусора** - отсеивание нерелевантных областей
- ✅ **Статистика** - подсчет найденных кодов по типам
- ✅ **Сохранение результатов** - аннотированные изображения и сегменты

## 📁 Структура проекта

```
labels_qr/
├── src/                          # Основной код
│   ├── __init__.py              # Инициализация пакета
│   ├── barcode_detector.py      # Интегрированный детектор
│   ├── barcode_reader.py        # Ридер штрих-кодов (pyzbar)
│   └── qr_reader.py             # Ридер QR-кодов (OpenCV)
├── data/                        # Входные изображения
├── output/                      # Результаты и сегменты
├── annotated_images/            # Аннотированные изображения
├── debug_images/                # Отладочные изображения
├── requirements.txt             # Зависимости
├── example_integrated.py        # Пример использования
└── README.md                    # Документация
```

## 🛠 Установка

1. **Создайте виртуальное окружение:**
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# или
source venv/bin/activate  # Linux/Mac
```

2. **Установите зависимости:**
```bash
pip install -r requirements.txt
```

## 📋 Зависимости

- `opencv-python>=4.5.0` - обработка изображений и детекция
- `numpy>=1.19.0` - работа с массивами
- `pyzbar>=0.1.9` - распознавание штрих-кодов

## 🎯 Использование

### Базовый пример

```python
from src.barcode_detector import IntegratedCodeDetector

# Создаем детектор
detector = IntegratedCodeDetector(
    save_annotated=True,      # Сохранять аннотированные изображения
    save_segments=True,       # Сохранять сегментированные изображения
    debug=True,              # Подробное логирование
    enable_recognition=True   # Включить распознавание кодов
)

# Обрабатываем изображение
result = detector.process_image("path/to/image.jpg")

print(f"Найдено кодов: {result['total_codes']}")
print(f"QR-коды: {result['qr_codes']}")
print(f"Штрих-коды: {result['barcodes']}")
print(f"Неопознанные: {result['unknown']}")

# Показываем найденные коды
for code in result['codes']:
    print(f"{code['type']}: {code['data']} (confidence={code['recognition_confidence']:.0f}%)")
```

### Командная строка

```bash
# Обработка одного изображения
python src/barcode_detector.py --single "data/image.jpg" --save-annotated --save-segments

# Обработка папки
python src/barcode_detector.py --input data --output results.json --save-annotated --save-segments

# С отладкой
python src/barcode_detector.py --single "data/image.jpg" --debug --save-debug-images
```

### Примеры

```bash
# Запуск примера
python example_integrated.py

# Тест на готовых сегментах
python test_direct_readers.py
```

## 🔧 Алгоритм работы

### 1. Детекция сегментов
- Конвертация в оттенки серого
- Вычисление градиентов Собеля
- Морфологические операции
- Поиск контуров
- Фильтрация по площади и форме

### 2. Распознавание кодов
Для каждого найденного сегмента:
- **Проверка QR-кода** - использует OpenCV QRCodeDetector
- **Проверка штрих-кода** - использует pyzbar
- **Классификация** - QR_CODE, BARCODE или UNKNOWN

### 3. Результаты
- Статистика по типам кодов
- Данные распознанных кодов
- Аннотированные изображения
- Сегментированные области

## 📊 Формат результатов

```json
{
  "file": "path/to/image.jpg",
  "total_codes": 3,
  "qr_codes": 1,
  "barcodes": 2,
  "unknown": 0,
  "codes": [
    {
      "type": "QR_CODE",
      "data": "https://example.com",
      "code_type": "QR_CODE",
      "recognition_confidence": 100,
      "recognition_method": "detectAndDecode",
      "rect": {"x": 100, "y": 50, "width": 80, "height": 80},
      "area": 6400,
      "aspect_ratio": 1.0
    },
    {
      "type": "BARCODE",
      "data": "4630111528740",
      "code_type": "EAN13",
      "recognition_confidence": 90,
      "recognition_method": "original",
      "rect": {"x": 200, "y": 100, "width": 200, "height": 50},
      "area": 10000,
      "aspect_ratio": 4.0
    }
  ],
  "annotated_image": "annotated_images/image_annotated.jpg",
  "segmented_images": [
    "output/image_segment_1_QR_CODE.jpg",
    "output/image_segment_2_BARCODE.jpg"
  ]
}
```

## 🎨 Визуализация

- **Аннотированные изображения** - оригинал с выделенными кодами
  - 🔴 Красный - QR-коды
  - 🟢 Зеленый - штрих-коды
  - 🔵 Синий - неопознанные области

- **Сегментированные изображения** - вырезанные области с цветными рамками

## 🔍 Отладка

Включите отладку для подробного логирования:

```python
detector = IntegratedCodeDetector(debug=True, save_debug_images=True)
```

Отладочные изображения сохраняются в `debug_images/`:
- Промежуточные этапы обработки
- Найденные контуры
- Результаты фильтрации

## 📈 Производительность

- **Детекция** - ~100-500ms на изображение
- **Распознавание** - ~50-200ms на сегмент
- **Точность** - 85-95% для качественных изображений

## 🐛 Известные ограничения

1. **Качество изображения** - влияет на точность детекции
2. **Угол наклона** - коды должны быть относительно горизонтальными
3. **Размер кодов** - слишком маленькие коды могут не распознаться
4. **Освещение** - плохое освещение снижает точность

## 🤝 Вклад в проект

1. Fork репозитория
2. Создайте feature branch
3. Внесите изменения
4. Добавьте тесты
5. Создайте Pull Request

## 📄 Лицензия

MIT License

## 📞 Поддержка

При возникновении проблем:
1. Проверьте качество входных изображений
2. Включите отладку (`debug=True`)
3. Проверьте логи на наличие ошибок
4. Убедитесь в корректности установки зависимостей