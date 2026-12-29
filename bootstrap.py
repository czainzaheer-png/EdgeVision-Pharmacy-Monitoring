import shutil, sys, subprocess, socket, webbrowser, time, urllib.request
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError

def ready():
    try:
        return all(version(k)==v for k,v in (line.split('==') for line in Path('requirements.txt').read_text().splitlines() if line))
    except PackageNotFoundError: return False

def setup():
    if sys.version_info[:2]!=(3,12) or sys.maxsize<2**32: sys.exit('64-bit Python 3.12 required')
    with open('runtime/setup.log','a') as log:
        def call(*args):
            subprocess.check_call([sys.executable,'-m',*args],stdout=log,stderr=subprocess.STDOUT)
        if not ready():
            print('First setup may take several minutes. See runtime/setup.log for progress.')
            uv=shutil.which('uv')
            if uv:
                subprocess.check_call([uv,'pip','install','--python',sys.executable,'-r','requirements.txt'],stdout=log,stderr=subprocess.STDOUT)
            else:
                call('ensurepip','--upgrade')
                call('pip','install','--only-binary=:all:','--timeout','180','-r','requirements.txt')
        if not ready(): sys.exit('Dependency check failed')
        call('src.check_detector')

def serve():
    result = subprocess.run([sys.executable, 'import_v1.py'])
    if result.returncode:
        print('Checkpoint verification failed. Starting with activity recognition unavailable.')
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    app=subprocess.Popen([sys.executable,'-m','streamlit','run','app.py','--server.address=127.0.0.1','--server.headless=true','--server.port='+str(port)])
    for _ in range(120):
        if app.poll() is not None: sys.exit(1)
        try:
            with urllib.request.urlopen(url+'/_stcore/health',timeout=1) as response:
                if response.status==200:
                    print(url)
                    webbrowser.open(url)
                    break
        except OSError: time.sleep(.5)
    sys.exit(app.wait())

if __name__=='__main__':
    serve() if 'serve' in sys.argv else setup()
