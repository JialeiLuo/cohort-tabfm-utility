"""Commit and push a milestone only after verifying that its GitHub repository is private."""
from pathlib import Path
import argparse
import json
import subprocess

ROOT=Path(__file__).resolve().parents[1]
GH=ROOT/'.tools/gh'

def run(*args, capture=False):
    result=subprocess.run(list(map(str,args)),cwd=ROOT,check=True,text=True,
                          stdout=subprocess.PIPE if capture else None)
    return result.stdout.strip() if capture else None

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--message',required=True)
    args=parser.parse_args()
    if run('git','branch','--show-current',capture=True)!='main':
        raise SystemExit('Sync expects main; review branch work before publishing.')
    remote=run('git','remote','get-url','origin',capture=True)
    if not remote.startswith('https://github.com/') or '@' in remote:
        raise SystemExit('Expected a credential-free GitHub HTTPS origin.')
    repo=json.loads(run(GH,'repo','view','--json','nameWithOwner,isPrivate,url',capture=True))
    if not repo['isPrivate']:
        raise SystemExit('Refusing to publish: repository is not private.')
    run('git','fetch','origin','main')
    if run('git','rev-list','--count','HEAD..origin/main',capture=True)!='0':
        raise SystemExit('Remote has commits not incorporated locally. Review and merge; do not force-push.')
    run('git','add','--all')
    staged=run('git','diff','--cached','--name-only',capture=True).splitlines()
    for name in staged:
        parts=Path(name).parts
        if any(p in {'.venv','.cache','.tools','__pycache__','work','models'} for p in parts):
            raise SystemExit('Unexpected local-only path staged: '+name)
        if name.endswith(('.ckpt','.safetensors','.pem','.key')):
            raise SystemExit('Unexpected sensitive/model file staged: '+name)
    if staged:
        run('git','commit','-m',args.message)
    run('git','push','origin','main')
    local=run('git','rev-parse','HEAD',capture=True)
    remote_commit=run('git','ls-remote','origin','refs/heads/main',capture=True).split()[0]
    current=json.loads(run(GH,'repo','view','--json','isPrivate,url',capture=True))
    if local!=remote_commit or not current['isPrivate']:
        raise SystemExit('Post-push verification failed.')
    print('Verified private repository:',current['url'])
    print('Verified main commit:',local)

if __name__=='__main__': main()
