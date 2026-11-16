"""Refresh current environment records without installing or changing packages."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import subprocess

ROOT=Path(__file__).resolve().parents[1]
ENVIRONMENTS={
    'research':('work/tabpfn-py312/bin/python','work/model-cache/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt'),
    'iris_installation_example':('cohort-tabpfn/.venv/bin/python','cohort-tabpfn/models/tabpfn-v2-classifier.ckpt'),
}
QUERY='''import json,platform,sys
from importlib.metadata import distributions
print(json.dumps(dict(python=platform.python_version(),python_build=sys.version,architecture=platform.machine(),macos=platform.mac_ver()[0],packages={d.metadata['Name']:d.version for d in sorted(distributions(),key=lambda d:d.metadata['Name'].lower())})))
'''

def main():
    output=ROOT/'environments'
    output.mkdir(exist_ok=True)
    records={}
    # Collect everything first, so an unavailable environment does not leave partial records.
    freezes={}
    for name,(python,checkpoint) in ENVIRONMENTS.items():
        record=json.loads(subprocess.check_output([str(ROOT/python),'-c',QUERY],text=True))
        record['python_path_relative_to_project']=python
        record['model_family']='TabPFN V2'
        record['checkpoint_path_relative_to_project']=checkpoint
        record['checkpoint_sha256']=hashlib.sha256((ROOT/checkpoint).read_bytes()).hexdigest()
        records[name]=record
        freezes[name]=subprocess.check_output([str(ROOT/python),'-m','pip','--disable-pip-version-check','--no-cache-dir','freeze'],text=True)
        if any('://' in line or ' @ ' in line for line in freezes[name].splitlines()):
            raise SystemExit('Dependency snapshot contains a direct URL; review before recording.')
    git_version=subprocess.check_output(['git','--version'],text=True).strip()
    gh_version=subprocess.check_output([str(ROOT/'.tools/gh'),'--version'],text=True).splitlines()[0]
    snapshot=dict(verified_at=datetime.now(ZoneInfo('Europe/London')).isoformat(timespec='seconds'),
        timezone='Europe/London',active_research_environment='research',
        tools=dict(git=git_version,github_cli=gh_version),environments=records)
    for name,text in freezes.items():
        (output/f'{name}-requirements.txt').write_text(text)
    (output/'versions.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    primary=['tabpfn','torch','numpy','scipy','scikit-learn','pandas','matplotlib','huggingface_hub']
    def package(record,name):
        packages={key.lower().replace('_','-'):value for key,value in record['packages'].items()}
        return packages.get(name.replace('_','-'),'not installed')
    research,iris=records['research'],records['iris_installation_example']
    lines=['# Software and model versions','',
        'Current installed versions, verified '+snapshot['verified_at']+'. The research environment is the default for continuing the pipeline. The Iris environment is retained as a separate installation example; its results are not pooled with research results.','',
        '| Component | Active research environment | Iris installation example |',
        '|---|---|---|',
        f"| Python | {research['python']} | {iris['python']} |"]
    for name in primary:
        lines.append(f'| {name} | {package(research,name)} | {package(iris,name)} |')
    lines += [f"| Architecture | {research['architecture']} | {iris['architecture']} |",
        f"| macOS | {research['macos']} | {iris['macos']} |",'',
        '## Package version versus pretrained model','',
        'The active Python package is TabPFN '+package(research,'tabpfn')+', explicitly selecting pretrained model V2. Those are different version identifiers. The two environments also use different checkpoint files; sharing the V2 family name does not make their exact weights identical.','',
        '| Environment | Checkpoint filename | SHA256 |','|---|---|---|']
    for name,record in records.items():
        lines.append(f"| {name} | {Path(record['checkpoint_path_relative_to_project']).name} | `{record['checkpoint_sha256']}` |")
    lines += ['', 'Research inference settings used in the latest baseline: CPU, two ensemble estimators, four PyTorch threads, model seed 42, fit_preprocessors mode. Data seeds, exact versions, checkpoint and neural-state hashes are also saved with each experiment in its metadata.json. The current central record does not replace those historical records.','',
        '## Complete dependency snapshots','',
        '- [Research environment](environments/research-requirements.txt): all pip-frozen installed research dependencies.',
        '- [Iris example environment](environments/iris_installation_example-requirements.txt): all pip-frozen installed example dependencies.',
        '- [Machine-readable versions](environments/versions.json): Python build, full installed package versions, model hashes, platform and tooling.',
        '- Original run snapshots remain preserved in outputs/requirements-pilot.txt and cohort-tabpfn/requirements-lock.txt.','',
        'These are installed-environment snapshots, not a universal cross-platform lock. The existing runs were on Intel macOS; recreating them on another operating system may require different platform packages. Create a separate Python environment with the recorded Python version before installing the appropriate requirements file. Download model weights separately and verify their SHA256.','',
        '## Keep the record current','',
        'Before a new experiment, verify the intended environment and run:', '',
        '```sh','python3 scripts/record_versions.py','```','',
        'This reads both existing environments and model files, updates this page plus environments/, and does not install or upgrade anything. Keep these changes in the milestone commit and push them with the experiment. If an environment changes, describe why in PROGRESS.md and retain the original metadata of previous experiments. Git history preserves earlier central snapshots.','',
        'Tooling: '+git_version+'; '+gh_version+'.',
        'Environments, caches, model binaries and authentication credentials remain excluded from Git. Only version records and research work are uploaded.','']
    (ROOT/'ENVIRONMENT.md').write_text('\n'.join(lines))
    print('Verified and recorded both Python environments, complete dependencies and model hashes.')

if __name__=='__main__': main()
