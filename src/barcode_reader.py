#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Простой Barcode ридер для распознавания штрих-кодов на изображениях
Использует библиотеку pyzbar для точного декодирования EAN-13 и других типов штрих-кодов
"""

import cv2
import numpy as np
import os
import logging
from typing import Optional, Dict, List, Tuple
from pyzbar import pyzbar

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class BarcodeReader:
    """
    Класс для чтения штрих-кодов с изображений с использованием pyzbar
    """
    
    def __init__(self):
        logger.info("Barcode Reader инициализирован (pyzbar)")
    

    def read_barcode_from_array(self, image_array: np.ndarray) -> Dict:
        """
        Читает штрих-код с numpy массива изображения
        
        Args:
            image_array: Массив изображения (BGR или grayscale)
            
        Returns:
            Dict с результатами распознавания
        """
        try:
            logger.info(f"Обработка массива изображения: {image_array.shape}")
            
            # Пытаемся распознать штрих-код
            result = self._detect_barcode(image_array)
            
            # Добавляем информацию о массиве
            result['image_shape'] = image_array.shape
            
            return result
            
        except Exception as e:
            logger.error(f"Ошибка при чтении штрих-кода из массива: {e}")
            return {
                'success': False,
                'error': str(e),
                'data': None,
                'barcode_type': None,
                'image_shape': image_array.shape if hasattr(image_array, 'shape') else None
            }
    
    def _detect_barcode(self, image: np.ndarray) -> Dict:
        """
        Внутренний метод для детекции штрих-кода с использованием pyzbar
        
        Args:
            image: Изображение (BGR или grayscale)
            
        Returns:
            Dict с результатами детекции
        """
        try:
            # Конвертируем в оттенки серого если нужно
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            logger.debug(f"Обработка изображения размером: {gray.shape}")
            
            # Пробуем разные методы предобработки для улучшения распознавания
            methods = [
                ("original", gray),
                ("contrast", self._enhance_contrast(gray)),
                ("blur", cv2.GaussianBlur(gray, (3, 3), 0)),
                ("median", cv2.medianBlur(gray, 3)),
                ("bilateral", cv2.bilateralFilter(gray, 9, 75, 75)),
                ("morphology", self._apply_morphology(gray))
            ]
            
            best_result = {'success': False, 'confidence': 0}
            
            for method_name, processed_image in methods:
                logger.debug(f"Пробуем метод: {method_name}")
                
                # Декодируем штрих-коды с помощью pyzbar
                barcodes = pyzbar.decode(processed_image)
                
                if barcodes:
                    # Берем первый найденный штрих-код
                    barcode = barcodes[0]
                    
                    # Извлекаем данные
                    barcode_data = barcode.data.decode('utf-8')
                    barcode_type = barcode.type
                    
                    # Вычисляем уверенность (простая эвристика)
                    confidence = self._calculate_confidence(barcode, processed_image)
                    
                    logger.info(f"Найден {barcode_type} штрих-код: {barcode_data} (метод: {method_name})")
                    
                    result = {
                        'success': True,
                        'data': barcode_data,
                        'barcode_type': barcode_type,
                        'confidence': confidence,
                        'method': method_name,
                        'rect': {
                            'x': barcode.rect.left,
                            'y': barcode.rect.top,
                            'width': barcode.rect.width,
                            'height': barcode.rect.height
                        },
                        'polygon': [(point.x, point.y) for point in barcode.polygon]
                    }
                    
                    # Если это EAN-13, это лучший результат
                    if barcode_type == 'EAN13':
                        return result
                    
                    # Иначе сохраняем как лучший результат пока
                    if confidence > best_result.get('confidence', 0):
                        best_result = result
            
            if best_result['success']:
                logger.info(f"Штрих-код успешно распознан методом {best_result.get('method', 'неизвестно')}")
                return best_result
            else:
                logger.warning("Штрих-код не найден ни одним методом")
                return {
                    'success': False,
                    'error': 'Штрих-код не найден',
                    'data': None,
                    'barcode_type': None
                }
            
        except Exception as e:
            logger.error(f"Ошибка при детекции штрих-кода: {e}")
            return {
                'success': False,
                'error': str(e),
                'data': None,
                'barcode_type': None
            }
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Улучшает контраст изображения
        """
        try:
            # CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            return clahe.apply(image)
        except Exception as e:
            logger.debug(f"Ошибка при улучшении контраста: {e}")
            return image
    
    def _apply_morphology(self, image: np.ndarray) -> np.ndarray:
        """
        Применяет морфологические операции для очистки изображения
        """
        try:
            # Создаем ядро для морфологических операций
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            
            # Применяем открытие (эрозия + дилатация)
            opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
            
            # Применяем закрытие (дилатация + эрозия)
            closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
            
            return closed
        except Exception as e:
            logger.debug(f"Ошибка при морфологических операциях: {e}")
            return image
    
    def _calculate_confidence(self, barcode, image: np.ndarray) -> float:
        """
        Вычисляет уверенность в распознавании штрих-кода
        """
        try:
            confidence = 50.0  # Базовая уверенность
            
            # Бонус за тип штрих-кода
            if barcode.type == 'EAN13':
                confidence += 30
            elif barcode.type in ['CODE128', 'CODE39']:
                confidence += 20
            
            # Бонус за размер (большие штрих-коды обычно лучше распознаются)
            rect = barcode.rect
            area = rect.width * rect.height
            if area > 1000:
                confidence += 10
            elif area > 500:
                confidence += 5
            
            # Бонус за соотношение сторон (штрих-коды обычно длинные)
            aspect_ratio = max(rect.width, rect.height) / min(rect.width, rect.height)
            if aspect_ratio > 2:
                confidence += 10
            
            return min(100.0, confidence)
            
        except Exception as e:
            logger.debug(f"Ошибка при вычислении уверенности: {e}")
            return 50.0
    
    def has_barcode(self, image: np.ndarray) -> Dict:
        """
        Проверяет, есть ли штрих-код на изображении
        
        Args:
            image: Изображение для проверки (BGR или grayscale)
            
        Returns:
            Dict с результатами проверки
        """
        try:
            # Конвертируем в оттенки серого если нужно
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Пробуем разные методы предобработки
            methods = [
                ("original", gray),
                ("contrast", self._enhance_contrast(gray)),
                ("blur", cv2.GaussianBlur(gray, (3, 3), 0)),
                ("median", cv2.medianBlur(gray, 3)),
                ("bilateral", cv2.bilateralFilter(gray, 9, 75, 75)),
                ("morphology", self._apply_morphology(gray))
            ]
            
            for method_name, processed_image in methods:
                # Декодируем штрих-коды с помощью pyzbar
                barcodes = pyzbar.decode(processed_image)
                
                if barcodes:
                    # Берем первый найденный штрих-код
                    barcode = barcodes[0]
                    barcode_data = barcode.data.decode('utf-8')
                    barcode_type = barcode.type
                    confidence = self._calculate_confidence(barcode, processed_image)
                    
                    return {
                        'has_barcode': True,
                        'barcode_type': barcode_type,
                        'data': barcode_data,
                        'confidence': confidence,
                        'method': method_name,
                        'total_found': len(barcodes)
                    }
            
            return {
                'has_barcode': False,
                'barcode_type': None,
                'data': None,
                'confidence': 0,
                'method': None,
                'total_found': 0
            }
            
        except Exception as e:
            logger.error(f"Ошибка при проверке наличия штрих-кода: {e}")
            return {
                'has_barcode': False,
                'barcode_type': None,
                'data': None,
                'confidence': 0,
                'method': None,
                'total_found': 0,
                'error': str(e)
            }
    


def main():
    """
    Пример использования BarcodeReader
    """
    print("=== ПРИМЕР ИСПОЛЬЗОВАНИЯ BARCODE READER (PYZBAR) ===")
    
    # Создаем Barcode ридер
    barcode_reader = BarcodeReader()
    
    # Путь к изображению (замените на свой)
    image_path = "output/2025-07-18 11.23.20_segment_1_BARCODE_rect.jpg"  # Пример пути
    
    # Проверяем существование файла
    if not os.path.exists(image_path):
        print(f"❌ Файл не найден: {image_path}")
        print("📝 Пожалуйста, укажите правильный путь к изображению со штрих-кодом")
        return
    
    print(f"🔍 Чтение штрих-кода из: {image_path}")
    
    # Читаем штрих-код
    result = barcode_reader.read_barcode_from_image(image_path)
    
    if result['success']:
        print(f"✅ Штрих-код успешно распознан!")
        print(f"📄 Данные: {result['data']}")
        print(f"🏷️  Тип: {result['barcode_type']}")
        print(f"🔧 Метод: {result.get('method', 'неизвестно')}")
        print(f"📊 Уверенность: {result['confidence']:.1f}%")
        
        if result.get('rect'):
            rect = result['rect']
            print(f"📍 Координаты: x={rect['x']}, y={rect['y']}, w={rect['width']}, h={rect['height']}")
        
        # Проверяем, является ли это EAN-13
        if result['barcode_type'] == 'EAN13':
            print(f"🎯 Это EAN-13 штрих-код!")
            print(f"🔢 Полный номер: {result['data']}")
            
            # Проверяем контрольную сумму
            if len(result['data']) == 13:
                print(f"✅ Длина корректная (13 цифр)")
            else:
                print(f"⚠️  Неожиданная длина: {len(result['data'])} цифр")
            
    else:
        print(f"❌ Не удалось распознать штрих-код")
        print(f"🚫 Ошибка: {result.get('error', 'неизвестная ошибка')}")
    
    print(f"\n📊 Информация об изображении:")
    print(f"   Размер: {result.get('image_shape', 'неизвестно')}")
    print(f"   Файл: {result.get('file_path', 'неизвестно')}")


if __name__ == "__main__":
    main()