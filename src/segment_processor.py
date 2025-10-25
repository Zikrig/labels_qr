#!/usr/bin/env python3
"""
Класс для обработки изображений: детекция сегментов и их распознавание
"""

import cv2
import numpy as np
import os
import logging
from typing import List, Dict, Tuple
from .barcode_reader import BarcodeReader
from .qr_reader import QRReader

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SegmentProcessor:
    """
    Класс для обработки изображений: детекция сегментов и их распознавание
    """
    
    def __init__(self, debug: bool = False):
        """
        Инициализация процессора сегментов
        
        Args:
            debug: Включить отладочный вывод
        """
        self.debug = debug
        
        # Создаем папки для результатов
        self.annotated_dir = "annotated_images"
        os.makedirs(self.annotated_dir, exist_ok=True)
        
        # Инициализируем ридеры
        try:
            self.barcode_reader = BarcodeReader()
            self.qr_reader = QRReader()
            logger.info("Ридеры инициализированы")
        except Exception as e:
            logger.error(f"Ошибка инициализации ридеров: {e}")
            raise
    
    def detect_segments(self, image: np.ndarray) -> List[Dict]:
        """
        Детекция сегментов на изображении (точная копия алгоритма из barcode_detector)
        
        Args:
            image: Входное изображение
            
        Returns:
            Список найденных сегментов с координатами
        """
        if self.debug:
            logger.info("Начинаем детекцию сегментов")
        
        segments = []
        
        try:
            # Конвертируем в оттенки серого
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Вычисляем градиент Собеля в направлениях x и y
            blurred_for_grad = cv2.GaussianBlur(gray, (9, 9), 0)
            gradX = cv2.Sobel(blurred_for_grad, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
            gradY = cv2.Sobel(blurred_for_grad, ddepth=cv2.CV_32F, dx=0, dy=1, ksize=-1)
            
            # Вычитаем y-градиент из x-градиента
            gradient = cv2.subtract(gradX, gradY)
            gradient = cv2.convertScaleAbs(gradient)
            
            if self.debug:
                logger.info("Градиент вычислен")
            
            # Размытие и пороговая обработка
            blurred = cv2.blur(gradient, (7, 7))
            (_, thresh) = cv2.threshold(blurred, 225, 255, cv2.THRESH_BINARY)
            
            if self.debug:
                logger.info("Пороговая обработка выполнена")
            
            # Морфологические операции для закрытия пробелов
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 7))
            closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            
            # Серия эрозий и дилатаций
            closed = cv2.erode(closed, None, iterations=4)
            closed = cv2.dilate(closed, None, iterations=4)
            
            # Дополнительная очистка
            horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 50))
            closed = cv2.erode(closed, horizontal_kernel, iterations=1)
            closed = cv2.dilate(closed, horizontal_kernel, iterations=1)
            
            small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            closed = cv2.erode(closed, small_kernel, iterations=1)
            closed = cv2.dilate(closed, small_kernel, iterations=1)
            
            if self.debug:
                logger.info("Морфологические операции выполнены")
            
            # Поиск контуров
            final_image = closed.copy()
            contours, _ = cv2.findContours(final_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if self.debug:
                logger.info(f"Найдено {len(contours)} контуров")
            
            # Сортируем контуры по площади и берем самые большие
            contours = sorted(contours, key=cv2.contourArea, reverse=True)
            
            if self.debug:
                logger.info(f"Обрабатываем ВСЕ {len(contours)} контуров без фильтрации")
            
            for i, c in enumerate(contours):  # Берем ВСЕ контуры без фильтрации
                area = cv2.contourArea(c)
                
                if self.debug:
                    logger.info(f"Контур {i+1}: area={area:.0f}")
                
                # Дополнительная фильтрация по форме
                perimeter = cv2.arcLength(c, True)
                if perimeter == 0:
                    continue
                
                # Компактность (4π*площадь/периметр²) - для штрих-кодов должна быть низкой
                compactness = 4 * np.pi * area / (perimeter * perimeter)
                
                # Вычисляем повернутый ограничивающий прямоугольник
                rect = cv2.minAreaRect(c)
                
                # Получаем точки прямоугольника
                try:
                    box = cv2.boxPoints(rect)
                except:
                    box = cv2.cv.BoxPoints(rect)
                
                box = np.int32(box)
                
                # Проверяем соотношение сторон (штрих-коды обычно длинные и узкие)
                width = rect[1][0]
                height = rect[1][1]
                aspect_ratio = max(width, height) / min(width, height)
                
                if aspect_ratio > 2.0:  # Минимальное соотношение сторон
                    # Вычисляем ограничивающий прямоугольник
                    x = int(min(box[:, 0]))
                    y = int(min(box[:, 1]))
                    w = int(max(box[:, 0]) - min(box[:, 0]))
                    h = int(max(box[:, 1]) - min(box[:, 1]))
                    
                    # Добавляем отступ
                    padding = 35
                    x1 = max(0, x - padding)
                    y1 = max(0, y - padding)
                    x2 = min(image.shape[1], x + w + padding)
                    y2 = min(image.shape[0], y + h + padding)
                    
                    segment_info = {
                        'index': len(segments) + 1,
                        'contour': c,
                        'area': area,
                        'aspect_ratio': aspect_ratio,
                        'compactness': compactness,
                        'original_rect': {'x': x, 'y': y, 'width': w, 'height': h},
                        'padded_rect': {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'width': x2-x1, 'height': y2-y1}
                    }
                    segments.append(segment_info)
                    
                    if self.debug:
                        logger.info(f"Найден сегмент {len(segments)}: area={area:.0f}, ratio={aspect_ratio:.2f}, compactness={compactness:.3f}")
        
        except Exception as e:
            logger.error(f"Ошибка при детекции сегментов: {e}")
            contours = []
        
        if self.debug:
            logger.info(f"Обработано {len(segments)} сегментов")
        
        return segments
    
    def recognize_segment(self, image: np.ndarray, segment_info: Dict) -> Dict:
        """
        Распознавание кода в сегменте
        
        Args:
            image: Исходное изображение
            segment_info: Информация о сегменте
            
        Returns:
            Результат распознавания
        """
        rect = segment_info['padded_rect']
        x1, y1, x2, y2 = rect['x1'], rect['y1'], rect['x2'], rect['y2']
        
        # Вырезаем сегмент
        segment = image[y1:y2, x1:x2]
        
        if segment.size == 0:
            return {
                'type': 'UNKNOWN',
                'data': None,
                'confidence': 0,
                'method': 'empty_segment'
            }
        
        # Сначала проверяем QR-коды
        qr_result = self.qr_reader.has_qr_code(segment)
        
        if qr_result.get('has_qr_code'):
            return {
                'type': 'QR_CODE',
                'data': qr_result['data'],
                'confidence': qr_result.get('confidence', 100),
                'method': qr_result.get('method', 'qr_reader'),
                'barcode_type': 'QR_CODE'
            }
        
        # Если QR-код не найден, проверяем штрих-коды
        barcode_result = self.barcode_reader.has_barcode(segment)
        
        if barcode_result.get('has_barcode'):
            barcode_type = barcode_result.get('barcode_type', '')
            # Фильтруем QR-коды из результатов штрих-кодов
            if barcode_type == 'QRCODE':
                return {
                    'type': 'UNKNOWN',
                    'data': None,
                    'confidence': 0,
                    'method': 'qr_detected_as_barcode',
                    'barcode_type': None
                }
            else:
                return {
                    'type': 'BARCODE',
                    'data': barcode_result['data'],
                    'confidence': barcode_result.get('confidence', 0),
                    'method': barcode_result.get('method', 'barcode_reader'),
                    'barcode_type': barcode_type
                }
        
        # Если ничего не найдено
        return {
            'type': 'UNKNOWN',
            'data': None,
            'confidence': 0,
            'method': 'no_code_found',
            'barcode_type': None
        }
    
    def create_annotated_image(self, image: np.ndarray, segments: List[Dict], recognition_results: List[Dict]) -> np.ndarray:
        """
        Создание аннотированного изображения с боундингами и результатами распознавания
        
        Args:
            image: Исходное изображение
            segments: Список сегментов
            recognition_results: Результаты распознавания
            
        Returns:
            Аннотированное изображение
        """
        annotated = image.copy()
        
        # Цвета для разных типов кодов
        colors = {
            'QR_CODE': (0, 0, 255),      # Красный для QR-кодов
            'BARCODE': (0, 255, 0),      # Зеленый для штрих-кодов
            'UNKNOWN': (128, 128, 128)   # Серый для неопознанных
        }
        
        for i, (segment, result) in enumerate(zip(segments, recognition_results)):
            rect = segment['padded_rect']
            x1, y1, x2, y2 = rect['x1'], rect['y1'], rect['x2'], rect['y2']
            
            # Определяем цвет
            color = colors.get(result['type'], colors['UNKNOWN'])
            
            # Рисуем прямоугольник
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            
            # Создаем подпись
            if result['type'] == 'QR_CODE':
                label = f"QR #{segment['index']}: {result['data'][:20]}{'...' if len(result['data']) > 20 else ''}"
            elif result['type'] == 'BARCODE':
                barcode_type = result.get('barcode_type', '')
                label = f"BAR #{segment['index']} [{barcode_type}]: {result['data']}"
            else:
                label = f"UNKNOWN #{segment['index']}"
            
            # Позиция для текста
            text_y = max(y1 - 10, 20)
            
            # Рисуем фон для текста
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, 
                        (x1, text_y - text_height - 5), 
                        (x1 + text_width + 5, text_y + 5), 
                        color, -1)
            
            # Рисуем текст
            cv2.putText(annotated, label, (x1 + 2, text_y - 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Добавляем информацию о сегменте
            area = segment['area']
            confidence = result['confidence']
            info_text = f"A:{area:.0f} C:{confidence:.0f}%"
            cv2.putText(annotated, info_text, (x1, y2 + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return annotated
    
    def process_image(self, image_path: str) -> Dict:
        """
        Обработка одного изображения
        
        Args:
            image_path: Путь к изображению
            
        Returns:
            Результат обработки
        """
        if self.debug:
            logger.info(f"Обработка изображения: {image_path}")
        
        # Загружаем изображение
        image = cv2.imread(image_path)
        if image is None:
            return {'error': f'Не удалось загрузить изображение: {image_path}'}
        
        # Детекция сегментов
        segments = self.detect_segments(image)
        
        if not segments:
            return {
                'image_path': image_path,
                'segments_count': 0,
                'recognized_codes': 0,
                'qr_codes': 0,
                'barcodes': 0,
                'unknown': 0,
                'annotated_image': None
            }
        
        # Распознавание сегментов
        recognition_results = []
        for segment in segments:
            result = self.recognize_segment(image, segment)
            recognition_results.append(result)
            
            if self.debug:
                logger.info(f"Сегмент {segment['index']}: {result['type']} - {result['data']}")
        
        # Создание аннотированного изображения
        annotated = self.create_annotated_image(image, segments, recognition_results)
        
        # Сохранение аннотированного изображения
        filename = os.path.basename(image_path)
        name, ext = os.path.splitext(filename)
        annotated_path = os.path.join(self.annotated_dir, f"{name}_annotated{ext}")
        cv2.imwrite(annotated_path, annotated)
        
        # Подсчет статистики
        qr_codes = sum(1 for r in recognition_results if r['type'] == 'QR_CODE')
        barcodes = sum(1 for r in recognition_results if r['type'] == 'BARCODE')
        unknown = sum(1 for r in recognition_results if r['type'] == 'UNKNOWN')
        recognized_codes = qr_codes + barcodes
        
        result = {
            'image_path': image_path,
            'segments_count': len(segments),
            'recognized_codes': recognized_codes,
            'qr_codes': qr_codes,
            'barcodes': barcodes,
            'unknown': unknown,
            'annotated_image': annotated_path,
            'segments': segments,
            'recognition_results': recognition_results
        }
        
        if self.debug:
            logger.info(f"Результат: {recognized_codes} кодов из {len(segments)} сегментов")
            logger.info(f"QR: {qr_codes}, BAR: {barcodes}, UNK: {unknown}")
        
        return result
    
    def process_directory(self, directory_path: str) -> List[Dict]:
        """
        Обработка всех изображений в директории
        
        Args:
            directory_path: Путь к директории
            
        Returns:
            Список результатов обработки
        """
        if not os.path.exists(directory_path):
            return [{'error': f'Директория не найдена: {directory_path}'}]
        
        # Находим все изображения
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
        image_files = []
        
        for file in os.listdir(directory_path):
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_files.append(os.path.join(directory_path, file))
        
        if not image_files:
            return [{'error': f'В директории {directory_path} не найдено изображений'}]
        
        logger.info(f"Найдено {len(image_files)} изображений для обработки")
        
        results = []
        for image_path in image_files:
            result = self.process_image(image_path)
            results.append(result)
        
        return results
