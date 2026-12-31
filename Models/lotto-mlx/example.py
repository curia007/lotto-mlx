from pathlib import Path
import json
from lotto_mlx import LottoMLX

root=Path(__file__).resolve().parent
model=LottoMLX.from_pretrained(str(root),local_files_only=True)
inputs=json.loads((root/'example_inputs.json').read_text())
print('Powerball',model.config['through']['powerball'])
for name,v in model.powerball(inputs['powerball']).items():
    print(name,v['white']['picks'],'+',v['red']['picks'][0])
for session in ['day','night']:
    print('Idaho',session,model.config['through'][session])
    print({k:v['pick'] for k,v in model.pick3(session,inputs[session]).items()})
