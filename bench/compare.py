"""Fixed real BF16 workloads for upstream and standalone H3 Image HTTP servers."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import threading
import time
import urllib.request

PROMPTS = [
    "A teal ceramic teapot with a bamboo handle on a walnut table, soft morning sunlight.",
    "An orange paper fox on a navy blue desk, origami folds, soft studio lighting.",
    "A small red lighthouse on a cliff in a sea of mist, Japanese woodblock print.",
    "A blue and white sailing boat on a calm lake beneath snow-capped mountains, watercolor.",
    "A miniature yellow tram crossing a stone bridge, detailed architectural photography.",
    "A watercolor painting of a hillside village in autumn with a winding river.",
]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('dest', type=Path)
    p.add_argument('--port', type=int, default=18731)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--gpu', default='2,3')
    p.add_argument('--reference', type=Path)
    p.add_argument('--sizes', type=int, nargs='+', default=[1024, 2048])
    args = p.parse_args()
    args.dest.mkdir(parents=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, data=None, mime='application/json'):
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        req = urllib.request.Request(f'http://127.0.0.1:{args.port}'+path, data,
                                     {'Content-Type': mime})
        with opener.open(req, timeout=600) as resp:
            return resp.read()

    def sample():
        while not stop.wait(.3):
            raw = subprocess.check_output(['nvidia-smi', '-i', args.gpu,
                '--query-gpu=memory.used', '--format=csv,noheader,nounits'])
            memory.append(list(map(int, raw.split())))

    memory = []
    stop = threading.Event()
    threading.Thread(target=sample, daemon=True).start()
    print(request('/health').decode(), flush=True)
    def run(size, i, edit=False):
        key = ('edit' if edit else str(size)) + '-' + str(i)
        params = dict(size=f'{size}x{size}', seed=7823+i, min_generation_area=size*size,
                      prompt=PROMPTS[i % len(PROMPTS)] if not edit else
                      "Change the teapot to orange ceramic, keep the handle and table unchanged.")
        body, mime = params, 'application/json'
        if edit:
            src = (args.reference or args.dest) / f'{args.sizes[0]}-0.png'
            mime = 'multipart/form-data; boundary=H3ImageBench'
            body = b''.join((f'--H3ImageBench\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n').encode()
                            for k, v in params.items())
            body += (b'--H3ImageBench\r\nContent-Disposition: form-data; name="image"; filename="ref.png"\r\n'
                     b'Content-Type: image/png\r\n\r\n'+src.read_bytes()+b'\r\n--H3ImageBench--\r\n')
        start = time.monotonic()
        stages = {}
        job = json.loads(request('/v1/images/jobs', body, mime))
        url = '/v1/images/jobs/'+job['id']
        while job['status'] not in ['completed','failed','cancelled']:
            stages.setdefault(job['stage'], round(time.monotonic()-start, 3))
            time.sleep(.025)
            job = json.loads(request(url))
        if job['status'] != 'completed':
            raise RuntimeError(job)
        png = request(url+'/content')
        elapsed = time.monotonic()-start
        if not png.startswith(b'\x89PNG') or struct.unpack('>II', png[16:24]) != (size, size):
            raise ValueError('Invalid PNG or incorrect dimensions')
        (args.dest/(key+'.png')).write_bytes(png)
        result = dict(key=key, seconds=round(elapsed, 4), stages=stages,
                      sha256=hashlib.sha256(png).hexdigest(), canvas=job['canvas_size'],
                      seed=params['seed'], peak_mib=list(map(max, zip(*memory))))
        if args.reference:
            result['identical'] = png == (args.reference/(key+'.png')).read_bytes()
        print(json.dumps(result), flush=True)
        with (args.dest/'results.jsonl').open('a') as f:
            print(json.dumps(result), file=f)

    for s in args.sizes:
        for i in range(args.runs+1):
            run(s, i)
    for i in range(args.runs+1):
        run(args.sizes[0], i, True)
    stop.set()

if __name__ == '__main__':
    main()
