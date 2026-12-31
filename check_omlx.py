from pathlib import Path
import json,sys
import httpx2 as httpx

def client():
    settings=json.loads((Path.home()/'.omlx/settings.json').read_text())
    key=settings['auth'].get('api_key')
    return httpx.Client(base_url='http://127.0.0.1:8000',timeout=150,trust_env=False,
                        headers={'Authorization':'Bearer '+key} if key else {})

if __name__=='__main__':
    with client() as c:
        if '--scan' in sys.argv:
            r=c.post('/admin/api/reload')
            print('Scan',r.status_code)
        res=c.get('/v1/models')
        res.raise_for_status()
        ids=[m['id'] for m in res.json()['data'] if 'lotto-mlx' in m['id'].lower()]
        print('Available',ids)
        if len(ids)!=1:sys.exit(1)
        for q in ['Show the five Powerball predictions.','What are the five Idaho Pick 3 Night picks?','Show Idaho Pick 3 Day predictions.']:
            r=c.post('/v1/chat/completions',json=dict(model=ids[0],messages=[dict(role='user',content=q)],temperature=0,max_tokens=250))
            if r.status_code!=200:
                print(r.status_code,r.text[:300])
                sys.exit(1)
            print(r.json()['choices'][0]['message']['content'],flush=True)
