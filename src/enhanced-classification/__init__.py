"""
SMS Scam Detection Classification Module
Provides inference, evaluation, and model comparison capabilities.
"""

from .inference import EnhancedSMSClassifier, BaselineClassifier, load_classifier, SMSInferencer
from .evaluation import SMSClassificationEvaluator
from .classification import SMSScamClassifier

__all__ = [
    'EnhancedSMSClassifier',
    'BaselineClassifier',
    'load_classifier',
    'SMSInferencer',
    'SMSClassificationEvaluator',
    'SMSScamClassifier',
]

__version__ = '1.0.0'
