#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Упрощенный детектор штрих-кодов и QR-кодов
Только детекция и создание аннотированного изображения с боундингами
"""

import cv2
import numpy as np
import os
from typing import List, Dict, Tuple
import argparse
import logging

# Импортируем ридеры
try:
    from .barcode_reader import BarcodeReader
    from .qr_reader import QRReader
except ImportError:
    from barcode_reader import BarcodeReader
    from qr_reader import QRReader

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BarcodeDetector:
    """
    Упрощенный детектор кодов - только детекция и аннотация
    """
    
    def __init__(self, save_annotated: bool = False, annotated_dir: str = "annotated_images", 
                 debug: bool = False):
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
        self.save_annotated = save_annotated
        self.annotated_dir = annotated_dir
        self.debug = debug
        
        # Создаем директорию для аннотированных изображений
        if self.save_annotated:
            os.makedirs(self.annotated_dir, exist_ok=True)
        
        # Инициализируем ридеры
        try:
            self.barcode_reader = BarcodeReader()
            self.qr_reader = QRReader()
            logger.info("Ридеры инициализированы")
        except Exception as e:
            logger.error(f"Ошибка инициализации ридеров: {e}")
            self.barcode_reader = None
            self.qr_reader = None
        
        logger.info("Детектор кодов инициализирован")
        logger.info(f"OpenCV версия: {cv2.__version__}")
    
    def detect_codes(self, image: np.ndarray) -> List[Dict]:
        """
        Детекция кодов (штрих-коды + QR-коды) используя алгоритм из статьи
        """
        results = []
        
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
                
                # Проверяем соотношение сторон (штрих-коды обычно длинные и узкие, QR-коды квадратные)
                width = rect[1][0]
                height = rect[1][1]
                aspect_ratio = max(width, height) / min(width, height)
                
                # Принимаем все формы - штрих-коды (длинные), QR-коды (квадратные) и другие
                if aspect_ratio > 1.0:  # Минимальное ограничение - принимаем почти все
                    result = {
                        'type': 'CODE',  # Пока не знаем, что это - штрих-код или QR
                        'rect': {
                            'x': int(min(box[:, 0])),
                            'y': int(min(box[:, 1])),
                            'width': int(max(box[:, 0]) - min(box[:, 0])),
                            'height': int(max(box[:, 1]) - min(box[:, 1]))
                        },
                        'polygon': [(int(p[0]), int(p[1])) for p in box],
                        'area': area,
                        'aspect_ratio': aspect_ratio,
                        'compactness': compactness,
                        'detector': 'gradient_morphology',
                        'confidence': min(100, area / 1000),  # Простая оценка уверенности
                    }
                    results.append(result)
                    
                    if self.debug:
                        logger.info(f"Найден код {i+1}: area={area:.0f}, ratio={aspect_ratio:.2f}, compactness={compactness:.3f}")
        
        except Exception as e:
            logger.error(f"Ошибка при детекции кодов: {e}")
            contours = []
        
        return results
    
    def recognize_codes(self, image: np.ndarray, codes: List[Dict]) -> List[Dict]:
        """
        Распознавание кодов в найденных областях
        """
        if not codes:
            return codes
        
        for i, code in enumerate(codes):
            rect = code['rect']
            x, y, w, h = rect['x'], rect['y'], rect['width'], rect['height']
            
            # Базовое увеличение боундингов на 40 пикселей с каждой стороны
            base_padding = 10
            x1 = max(0, x - base_padding)
            y1 = max(0, y - base_padding)
            x2 = min(image.shape[1], x + w + base_padding)
            y2 = min(image.shape[0], y + h + base_padding)
            
            # Если форма далека от квадратной, добавляем еще 20 пикселей по длинной стороне
            aspect_ratio = max(w, h) / min(w, h)
            if aspect_ratio > 1.1:  # Если соотношение сторон больше 1.2
                extra_padding = 20
                if w > h:  # Ширина больше высоты (горизонтальный код)
                    x1 = max(0, x1 - extra_padding)
                    x2 = min(image.shape[1], x2 + extra_padding)
                else:  # Высота больше ширины (вертикальный код)
                    y1 = max(0, y1 - extra_padding)
                    y2 = min(image.shape[0], y2 + extra_padding)
            
            # Сохраняем увеличенные координаты для отображения
            code['expanded_rect'] = {
                'x': x1,
                'y': y1,
                'width': x2 - x1,
                'height': y2 - y1
            }
            
            # Вырезаем сегмент
            segment = image[y1:y2, x1:x2]
            
            if segment.size == 0:
                code['recognition'] = {'type': 'UNKNOWN', 'data': None, 'confidence': 0}
                continue
            
            # Сначала проверяем QR-коды
            qr_result = None
            if self.qr_reader:
                try:
                    qr_result = self.qr_reader.has_qr_code(segment)
                    if qr_result.get('has_qr_code'):
                        code['recognition'] = {
                            'type': 'QR_CODE',
                            'data': qr_result['data'],
                            'confidence': qr_result.get('confidence', 100),
                            'method': qr_result.get('method', 'qr_reader')
                        }
                        logger.info(f"Код {i+1}: QR-код найден - {qr_result['data']}")
                        continue
                except Exception as e:
                    logger.error(f"Ошибка при проверке QR-кода {i+1}: {e}")
            
            # Если QR-код не найден, проверяем штрих-коды
            barcode_result = None
            if self.barcode_reader:
                try:
                    barcode_result = self.barcode_reader.has_barcode(segment)
                    if barcode_result.get('has_barcode'):
                        barcode_type = barcode_result.get('barcode_type', '')
                        # Фильтруем QR-коды из результатов штрих-кодов
                        if barcode_type == 'QRCODE':
                            code['recognition'] = {
                                'type': 'UNKNOWN',
                                'data': None,
                                'confidence': 0,
                                'method': 'qr_detected_as_barcode'
                            }
                            logger.info(f"Код {i+1}: pyzbar определил QR-код как штрих-код - игнорируем")
                        else:
                            code['recognition'] = {
                                'type': 'BARCODE',
                                'data': barcode_result['data'],
                                'confidence': barcode_result.get('confidence', 0),
                                'method': barcode_result.get('method', 'barcode_reader'),
                                'barcode_type': barcode_type
                            }
                            logger.info(f"Код {i+1}: Штрих-код найден [{barcode_type}] - {barcode_result['data']}")
                        continue
                except Exception as e:
                    logger.error(f"Ошибка при проверке штрих-кода {i+1}: {e}")
            
            # Если ничего не найдено
            code['recognition'] = {
                'type': 'UNKNOWN',
                'data': None,
                'confidence': 0,
                'method': 'no_code_found'
            }
            logger.info(f"Код {i+1}: Не распознан")
        
        return codes
    
    def create_annotated_image(self, image: np.ndarray, codes: List[Dict], filename: str) -> str:
        """
        Создание аннотированного изображения с выделенными кодами и результатами распознавания
        """
        try:
            annotated = image.copy()
            
            # Цвета для разных типов кодов
            colors = {
                'QR_CODE': (0, 0, 255),      # Красный для QR-кодов
                'BARCODE': (0, 255, 0),      # Зеленый для штрих-кодов
                'UNKNOWN': (128, 128, 128)   # Серый для неопознанных
            }
            
            for i, code in enumerate(codes):
                # Используем увеличенные координаты для отображения
                rect = code.get('expanded_rect', code['rect'])
                x, y, w, h = rect['x'], rect['y'], rect['width'], rect['height']
                
                # Получаем результат распознавания
                recognition = code.get('recognition', {})
                code_type = recognition.get('type', 'UNKNOWN')
                data = recognition.get('data', 'N/A')
                confidence = recognition.get('confidence', 0)
                
                # Определяем цвет
                color = colors.get(code_type, colors['UNKNOWN'])
                
                # Рисуем прямоугольник
                cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 3)
                
                # Создаем подпись (подлиннее)
                if code_type == 'QR_CODE':
                    label = f"QR #{i+1}: {data[:30]}{'...' if len(data) > 30 else ''}"
                elif code_type == 'BARCODE':
                    barcode_type = recognition.get('barcode_type', '')
                    label = f"BAR #{i+1} [{barcode_type}]: {data}"
                else:
                    label = f"UNKNOWN #{i+1}"
                
                # Позиция для текста
                text_y = max(y - 10, 20)
                
                # Рисуем фон для текста
                (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(annotated, 
                            (x, text_y - text_height - 5), 
                            (x + text_width + 5, text_y + 5), 
                            color, -1)
                
                # Рисуем текст
                cv2.putText(annotated, label, (x + 2, text_y - 2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Добавляем информацию о коде
                area = code['area']
                aspect_ratio = code['aspect_ratio']
                info_text = f"A:{area:.0f} R:{aspect_ratio:.1f} C:{confidence:.0f}%"
                cv2.putText(annotated, info_text, (x, y + h + 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Сохраняем изображение
            name, ext = os.path.splitext(filename)
            annotated_path = os.path.join(self.annotated_dir, f"{name}_annotated{ext}")
            cv2.imwrite(annotated_path, annotated)
            
            logger.info(f"Аннотированное изображение сохранено: {annotated_path}")
            return annotated_path
            
        except Exception as e:
            logger.error(f"Ошибка при создании аннотированного изображения: {e}")
            return None
    
    def process_image(self, image_path: str) -> Dict:
        """
        Обработка одного изображения
        """
        if self.debug:
            logger.info(f"Обработка изображения: {image_path}")
        
        # Загружаем изображение
        image = cv2.imread(image_path)
        if image is None:
            return {'error': f'Не удалось загрузить изображение: {image_path}'}
        
        # Детекция кодов
        codes = self.detect_codes(image)
        
        if self.debug:
            logger.info(f"Найдено {len(codes)} кодов")
        
        # Распознавание кодов
        if codes:
            codes = self.recognize_codes(image, codes)
            
            # Подсчет статистики
            qr_codes = sum(1 for c in codes if c.get('recognition', {}).get('type') == 'QR_CODE')
            barcodes = sum(1 for c in codes if c.get('recognition', {}).get('type') == 'BARCODE')
            unknown = sum(1 for c in codes if c.get('recognition', {}).get('type') == 'UNKNOWN')
            
            logger.info(f"Результаты распознавания: QR={qr_codes}, BAR={barcodes}, UNK={unknown}")
        
        # Создание аннотированного изображения
            annotated_path = None
            if self.save_annotated and codes:
                filename = os.path.basename(image_path)
            annotated_path = self.create_annotated_image(image, codes, filename)
            
            return {
            'image_path': image_path,
            'codes_count': len(codes),
                'codes': codes,
            'annotated_image': annotated_path
        }
    
    def process_directory(self, directory_path: str) -> List[Dict]:
        """
        Обработка всех изображений в директории
        """
        if not os.path.exists(directory_path):
            return [{'error': f'Директория не найдена: {directory_path}'}]
        
        # Находим все изображения
        image_files = []
        for file in os.listdir(directory_path):
            if any(file.lower().endswith(ext) for ext in self.supported_formats):
                image_files.append(os.path.join(directory_path, file))
        
        if not image_files:
            return [{'error': f'В директории {directory_path} не найдено изображений'}]
        
        logger.info(f"Найдено {len(image_files)} изображений для обработки")
        
        results = []
        for image_path in image_files:
            result = self.process_image(image_path)
            results.append(result)
        
        return results


def main():
    """Основная функция для запуска из командной строки"""
    parser = argparse.ArgumentParser(description='Детектор штрих-кодов и QR-кодов')
    parser.add_argument('--input', '-i', required=True, help='Путь к изображению или директории')
    parser.add_argument('--save-annotated', action='store_true', help='Сохранять аннотированные изображения')
    parser.add_argument('--annotated-dir', default='annotated_images', help='Директория для аннотированных изображений')
    parser.add_argument('--debug', action='store_true', help='Включить отладочный вывод')
    
    args = parser.parse_args()
    
    # Инициализируем детектор
    detector = BarcodeDetector(
        save_annotated=args.save_annotated,
        annotated_dir=args.annotated_dir,
        debug=args.debug
    )
    
    # Проверяем, что это файл или директория
    if os.path.isfile(args.input):
        # Обрабатываем одно изображение
        result = detector.process_image(args.input)
        
        if result.get('error'):
            print(f"❌ Ошибка: {result['error']}")
        else:
            print(f"✅ Найдено кодов: {result['codes_count']}")
            if result.get('annotated_image'):
                print(f"📸 Аннотированное изображение: {result['annotated_image']}")
    
    elif os.path.isdir(args.input):
        # Обрабатываем директорию
        results = detector.process_directory(args.input)
        
        total_codes = sum(r.get('codes_count', 0) for r in results if not r.get('error'))
        total_images = len([r for r in results if not r.get('error')])
        
        print(f"✅ Обработано изображений: {total_images}")
        print(f"🎯 Найдено кодов: {total_codes}")
        
        # Показываем результаты по каждому изображению
        for result in results:
            if result.get('error'):
                print(f"❌ {os.path.basename(result.get('image_path', 'unknown'))}: {result['error']}")
            else:
                filename = os.path.basename(result['image_path'])
                print(f"📸 {filename}: {result['codes_count']} кодов")
    
    else:
        print(f"❌ Путь не найден: {args.input}")


if __name__ == "__main__":
    main()