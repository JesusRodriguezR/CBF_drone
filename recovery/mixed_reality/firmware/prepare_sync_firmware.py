"""Prepare a separate NanoCockpit build tree with timestamp-only clock sync.

The original firmware sources and existing build artifacts are preserved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source',default='~/Documents/Crazyflie/aideck-gap8-examples')
parser.add_argument('--destination',default='/tmp/pimiento_sync_firmware')
args = parser.parse_args()
source,dest = Path(args.source).expanduser(),Path(args.destination).resolve()
if dest.exists():
    raise SystemExit('Build destination already exists; choose a new --destination to preserve it.')
if not (source/'nanocockpit/examples/streamer/main.c').is_file():
    raise SystemExit('NanoCockpit source root not found')
shutil.copytree(source/'nanocockpit',dest/'nanocockpit',
                ignore=shutil.ignore_patterns('BUILD','client','__pycache__','.git','.venv'))
app = dest/'nanocockpit/examples/streamer'
main = (app/'main.c').read_text()
needle = '    cpx_init(&cpx);'
if main.count(needle) != 1:
    raise SystemExit('Unrecognized NanoCockpit main.c; manual review required.')
main = main.replace('#include "config.h"','#include "config.h"\n#include "clock_sync.h"',1)
main = main.replace(needle,needle+'\n    clock_sync_init(&cpx);',1)
(app/'main.c').write_text(main)
make = (app/'Makefile').read_text().replace('APP_SRCS += main.c','APP_SRCS += main.c clock_sync.c',1)
(app/'Makefile').write_text(make)
config = (app/'config.h').read_text()
config = re.sub(r'^\s*//\s*#define CPX_SPI_BIDIRECTIONAL\s*$', '#define CPX_SPI_BIDIRECTIONAL', config,flags=re.M)
if not re.search(r'^#define CPX_SPI_BIDIRECTIONAL\s*$',config,re.M):
    raise SystemExit('Could not enable the GAP8 bidirectional SPI path.')
(app/'config.h').write_text(config)
for name in ('clock_sync.c','clock_sync.h'):
    shutil.copy2(Path(__file__).parent/name,app/name)
manifest = {str(p.relative_to(dest)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (app/'main.c',app/'Makefile',app/'config.h',app/'clock_sync.c',app/'clock_sync.h')}
(dest/'clock_sync_manifest.json').write_text(json.dumps(manifest,indent=2))
print('Prepared clock-sync firmware source:',dest)
