#!/usr/bin/env python3
"""
Тестовый файл для обновленного детектора
"""

import sys
import os
sys.path.append('src')

from barcode_detector import BarcodeDetector

def main():
    print("🔧 Инициализация детектора...")
    detector = BarcodeDetector(
        save_annotated=True,
        annotated_dir="annotated_images",
        debug=True
    )
    print("✅ Детектор инициализирован")
    
    # Тестируем на одном изображении
    image_path = "data/2025-07-18 11.23.20.jpg"
    
    if not os.path.exists(image_path):
        print(f"❌ Файл не найден: {image_path}")
        return
    
    print(f"\n📸 Обработка: {image_path}")
    result = detector.process_image(image_path)
    
    if result.get('error'):
        print(f"❌ Ошибка: {result['error']}")
        return
    
    print(f"\n📊 Результаты:")
    print(f"   📁 Кодов найдено: {result['codes_count']}")
    
    if result.get('annotated_image'):
        print(f"   📸 Аннотированное изображение: {result['annotated_image']}")
    
    # Показываем детали распознавания
    print(f"\n🔍 Детали распознавания:")
    for i, code in enumerate(result['codes']):
        recognition = code.get('recognition', {})
        code_type = recognition.get('type', 'UNKNOWN')
        data = recognition.get('data', 'N/A')
        confidence = recognition.get('confidence', 0)
        
        print(f"   Код {i+1}: {code_type} - {data} (уверенность: {confidence:.0f}%)")

if __name__ == "__main__":
    main()
