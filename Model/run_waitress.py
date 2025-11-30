import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['MKL_THREADING_LAYER'] = 'GNU'

from waitress import serve
from ModelAPI import app

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f'Starting Model API on port {port}...')
    print('Press Ctrl+C to stop')
    try:
        serve(app, host='127.0.0.1', port=port, _quiet=False)
    except KeyboardInterrupt:
        print('\nServer stopped.')
