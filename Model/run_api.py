import os
import sys
import signal

# Disable Intel MKL threading to avoid crashes
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['MKL_THREADING_LAYER'] = 'GNU'

# Import after setting env vars
from ModelAPI import app

def signal_handler(sig, frame):
    print('\nShutting down gracefully...')
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    try:
        app.run(host='0.0.0.0', port=port, debug=False, use_reloader=False)
    except KeyboardInterrupt:
        print('\nServer stopped.')
        sys.exit(0)
    except Exception as e:
        print(f'Error: {e}', file=sys.stderr)
        sys.exit(1)
