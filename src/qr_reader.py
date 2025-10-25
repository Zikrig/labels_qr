#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Простой QR-код ридер для распознавания QR-кодов на изображениях
"""

import cv2
import numpy as np
import os
import logging
from typing import Optional, Dict, List, Tuple

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class QRReader:
    """
    Класс для чтения QR-кодов с изображений
    """
    
    def __init__(self):
        self.qr_detector = cv2.QRCodeDetector()
        logger.info("QR Reader инициализирован")
    
    def read_qr_from_array(self, image_array: np.ndarray) -> Dict:
        """
        Читает QR-код с numpy массива изображения
        
        Args:
            image_array: Массив изображения (BGR или grayscale)
            
        Returns:
            Dict с результатами распознавания
        """
        try:
            # Конвертируем в оттенки серого если нужно
            if len(image_array.shape) == 3:
                gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
            else:
                gray = image_array
            
            logger.info(f"Обработка массива изображения: {gray.shape}")
            
            # Пытаемся распознать QR-код
            result = self._detect_qr_code(gray)
            
            # Добавляем информацию о массиве
            result['image_shape'] = image_array.shape
            
            return result
            
        except Exception as e:
            logger.error(f"Ошибка при чтении QR-кода из массива: {e}")
            return {
                'success': False,
                'error': str(e),
                'data': None,
                'points': None,
                'image_shape': image_array.shape if hasattr(image_array, 'shape') else None
            }
    
    def _detect_qr_code(self, gray_image: np.ndarray) -> Dict:
        """
        Внутренний метод для детекции QR-кода
        
        Args:
            gray_image: Изображение в оттенках серого
            
        Returns:
            Dict с результатами детекции
        """
        try:
            # Пробуем разные методы распознавания
            methods = [
                self._try_detect_and_decode,
                self._try_detect_and_decode_multi,
                self._try_with_preprocessing
            ]
            
            for i, method in enumerate(methods):
                logger.debug(f"Пробуем метод {i+1}: {method.__name__}")
                result = method(gray_image)
                
                if result['success']:
                    logger.info(f"QR-код успешно распознан методом {method.__name__}")
                    return result
            
            # Если ни один метод не сработал
            logger.warning("QR-код не найден ни одним методом")
            return {
                'success': False,
                'error': 'QR-код не найден',
                'data': None,
                'points': None
            }
            
        except Exception as e:
            logger.error(f"Ошибка при детекции QR-кода: {e}")
            return {
                'success': False,
                'error': str(e),
                'data': None,
                'points': None
            }
    
    def _try_detect_and_decode(self, gray_image: np.ndarray) -> Dict:
        """
        Пробует стандартный метод detectAndDecode
        """
        try:
            retval, decoded_info, points, straight_qrcode = self.qr_detector.detectAndDecode(gray_image)
            
            if retval and decoded_info:
                # Проверяем, что decoded_info содержит текст, а не координаты
                qr_data = self._extract_text_from_decoded_info(decoded_info)
                
                if qr_data:
                    return {
                        'success': True,
                        'data': qr_data,
                        'points': points.tolist() if points is not None else None,
                        'method': 'detectAndDecode'
                    }
            
            return {'success': False}
            
        except Exception as e:
            logger.debug(f"detectAndDecode failed: {e}")
            return {'success': False}
    
    def _try_detect_and_decode_multi(self, gray_image: np.ndarray) -> Dict:
        """
        Пробует метод detectAndDecodeMulti для множественных QR-кодов
        """
        try:
            retval, decoded_info, points, straight_qrcode = self.qr_detector.detectAndDecodeMulti(gray_image)
            
            if retval and decoded_info and len(decoded_info) > 0:
                # Берем первый найденный QR-код
                first_data = self._extract_text_from_decoded_info(decoded_info[0])
                
                if first_data:
                    return {
                        'success': True,
                        'data': first_data,
                        'points': points[0].tolist() if points is not None and len(points) > 0 else None,
                        'method': 'detectAndDecodeMulti',
                        'total_codes': len(decoded_info)
                    }
            
            return {'success': False}
            
        except Exception as e:
            logger.debug(f"detectAndDecodeMulti failed: {e}")
            return {'success': False}
    
    def _try_with_preprocessing(self, gray_image: np.ndarray) -> Dict:
        """
        Пробует распознавание с предварительной обработкой изображения
        """
        try:
            # Применяем различные виды предобработки
            preprocessed_images = [
                gray_image,  # Оригинал
                cv2.convertScaleAbs(gray_image, alpha=1.2, beta=10),  # Увеличение контраста
                cv2.GaussianBlur(gray_image, (3, 3), 0),  # Размытие
                cv2.medianBlur(gray_image, 3),  # Медианное размытие
                cv2.bilateralFilter(gray_image, 9, 75, 75),  # Билатеральное размытие
            ]
            
            for i, processed_img in enumerate(preprocessed_images):
                logger.debug(f"Пробуем предобработку {i+1}")
                
                # Пробуем detectAndDecode на обработанном изображении
                retval, decoded_info, points, straight_qrcode = self.qr_detector.detectAndDecode(processed_img)
                
                if retval and decoded_info:
                    qr_data = self._extract_text_from_decoded_info(decoded_info)
                    
                    if qr_data:
                        return {
                            'success': True,
                            'data': qr_data,
                            'points': points.tolist() if points is not None else None,
                            'method': f'preprocessing_{i+1}'
                        }
            
            return {'success': False}
            
        except Exception as e:
            logger.debug(f"Preprocessing failed: {e}")
            return {'success': False}
    
    def _extract_text_from_decoded_info(self, decoded_info) -> Optional[str]:
        """
        Извлекает текст из decoded_info, проверяя что это не координаты
        """
        try:
            if isinstance(decoded_info, str):
                return decoded_info.strip() if decoded_info.strip() else None
            
            elif isinstance(decoded_info, (list, np.ndarray)):
                if len(decoded_info) > 0:
                    first_item = decoded_info[0]
                    
                    if isinstance(first_item, str):
                        return first_item.strip() if first_item.strip() else None
                    elif isinstance(first_item, (int, float)):
                        # Если это числа, значит это координаты, а не данные
                        logger.debug("decoded_info содержит координаты, а не текст")
                        return None
                    else:
                        text = str(first_item).strip()
                        return text if text and text != "None" else None
            
            return None
            
        except Exception as e:
            logger.debug(f"Ошибка при извлечении текста: {e}")
            return None
    
    def has_qr_code(self, image: np.ndarray) -> Dict:
        """
        Проверяет, есть ли QR-код на изображении
        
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
            
            # Пробуем разные методы распознавания
            methods = [
                self._try_detect_and_decode,
                self._try_detect_and_decode_multi,
                self._try_with_preprocessing
            ]
            
            for i, method in enumerate(methods):
                result = method(gray)
                
                if result['success']:
                    return {
                        'has_qr_code': True,
                        'data': result['data'],
                        'confidence': 100,  # QR-коды обычно распознаются с высокой уверенностью
                        'method': result.get('method', f'method_{i+1}'),
                        'points': result.get('points')
                    }
            
            return {
                'has_qr_code': False,
                'data': None,
                'confidence': 0,
                'method': None,
                'points': None
            }
            
        except Exception as e:
            logger.error(f"Ошибка при проверке наличия QR-кода: {e}")
            return {
                'has_qr_code': False,
                'data': None,
                'confidence': 0,
                'method': None,
                'points': None,
                'error': str(e)
            }
    

def main():
    """
    Пример использования QRReader
    """
    print("=== ПРИМЕР ИСПОЛЬЗОВАНИЯ QR READER ===")
    
    # Создаем QR ридер
    qr_reader = QRReader()
    
    # Путь к изображению (замените на свой)
    image_path = "data/2025-07-18 11.23.20.jpg"  # Пример пути
    
    # Проверяем существование файла
    if not os.path.exists(image_path):
        print(f"❌ Файл не найден: {image_path}")
        print("📝 Пожалуйста, укажите правильный путь к изображению с QR-кодом")
        return
    
    print(f"🔍 Чтение QR-кода из: {image_path}")
    
    # Читаем QR-код
    result = qr_reader.read_qr_from_image(image_path)
    
    if result['success']:
        print(f"✅ QR-код успешно распознан!")
        print(f"📄 Данные: {result['data']}")
        print(f"🔧 Метод: {result.get('method', 'неизвестно')}")
        
        if result.get('points'):
            print(f"📍 Координаты углов: {result['points']}")
        
        # Проверяем, является ли это ссылкой
        if result['data'].startswith(('http://', 'https://')):
            print(f"🔗 Это ссылка: {result['data']}")
        elif '@' in result['data']:
            print(f"📧 Это email: {result['data']}")
        elif result['data'].startswith('tel:'):
            print(f"📞 Это телефон: {result['data']}")
        else:
            print(f"📝 Это текст: {result['data']}")
            
    else:
        print(f"❌ Не удалось распознать QR-код")
        print(f"🚫 Ошибка: {result.get('error', 'неизвестная ошибка')}")
        
        # Пробуем найти множественные QR-коды
        print("\n🔍 Пробуем найти множественные QR-коды...")
        multi_result = qr_reader.read_multiple_qr_codes(image_path)
        
        if multi_result['success']:
            print(f"✅ Найдено {multi_result['total_codes']} QR-кодов:")
            for code in multi_result['codes']:
                print(f"  {code['index']}. {code['data']}")
        else:
            print("❌ Множественные QR-коды также не найдены")
    
    print(f"\n📊 Информация об изображении:")
    print(f"   Размер: {result.get('image_shape', 'неизвестно')}")
    print(f"   Файл: {result.get('file_path', 'неизвестно')}")


if __name__ == "__main__":
    main()
