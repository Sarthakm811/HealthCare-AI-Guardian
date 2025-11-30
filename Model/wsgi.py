#!/usr/bin/env python
"""
Lazy-loading Model API to avoid TensorFlow initialization issues on Windows
"""
import os
import sys
import logging

# Set environment before any tensorflow import
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lazy import ModelAPI only when needed
_model_api_app = None

def get_app():
    global _model_api_app
    if _model_api_app is None:
        logger.info("Loading Model API...")
        from ModelAPI import app
        _model_api_app = app
    return _model_api_app

# Export app for waitress
app = get_app()

if __name__ == '__main__':
    from waitress import serve
    port = int(os.environ.get('PORT', 5000))
    logger.info(f'Starting Model API on port {port}...')
    serve(app, host='127.0.0.1', port=port, _quiet=False)
