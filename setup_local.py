"""Rebuild the dashboard from the bundled snapshot without network access."""
import csv
from pathlib import Path
import os
import subprocess
import sys
from xml.sax.saxutils import escape

root = Path(__file__).resolve().parent
os.chdir(root)
archive = root/'idaho/archive.html'
if not archive.exists():
    with open('sources/idaho_draws.csv') as f:
        table=[]
        for day,session,digits in list(csv.reader(f))[1:]:
            balls=' '.join(f'<span class="number">{c}</span>' for c in digits)
            table.append(f'<td>{day} {session}</td><td class="winning-numbers">{balls}</td>')
        archive.write_text('\n'.join(table))
for template in Path('launch_agents').glob('*.plist.in'):
    path=Path(template.stem)
    if 'idaho' in path.name:
        path=Path('idaho')/path
    if not path.exists():
        path.write_text(template.read_text().replace('__PROJECT__',escape(str(root))))
for command in [['-m','research.dashboard'],['-m','idaho.run','--local']]:
    subprocess.run([sys.executable,*command],check=True)
print('Dashboard ready:',root/'Dashboard.html')
