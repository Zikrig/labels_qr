#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Пакет для детекции и распознавания штрих-кодов и QR-кодов
"""

from .barcode_detector import IntegratedCodeDetector
from .barcode_reader import BarcodeReader
from .qr_reader import QRReader

__version__ = "1.0.0"
__author__ = "Code Detection Team"

__all__ = [
    'IntegratedCodeDetector',
    'BarcodeReader', 
    'QRReader'
]
