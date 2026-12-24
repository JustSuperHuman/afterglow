"""Install the reviewed pair, packed sources and matching runtime locally.
Only known baseline hashes may be replaced. Keep the previous web entry and
the hashed JS it refers to available for rollback.
"""
from pathlib import Path
import hashlib,shutil,json,os,re,sys,argparse

ROOT=Path(__file__).resolve().parents[2]
W=ROOT/'artifacts/color-refine'
B=W/'baseline'
PUBLISH=ROOT/'native/publish'
WEB=W/'web-build'
NATIVE=ROOT/'native/Afterglow.Checks/bin/Release/net10.0-windows10.0.19041.0/win-x64'
MANIFEST=W/'installed.json'

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest().upper()

def validate(target):
    assert target.is_file() and not target.is_symlink(),target
    assert target.resolve().is_relative_to(ROOT),target

def check_web(source,target):
    # Refuse to overwrite any local edits to the page. Only change the Vite hash.
    def scrub(path):
        s=path.read_text(encoding='utf8')
        r,count=re.subn(r'assets/index-[\w-]+\.js','assets/index-APP.js',s)
        assert count==1
        return r
    assert scrub(source)==scrub(target),'Unexpected changes to the built HTML'
    bundles=[]
    for file in sorted((WEB/'assets').glob('*')):
        validate(file)
        path=ROOT/'dist/assets'/file.name
        if path.exists():
            validate(path)
            assert digest(file)==digest(path),path
        else:bundles.append((file,path))
    return bundles

def mapping(tag):
    baseline=json.loads((B/'installed.json').read_text())
    entries=[]
    for rel,sha in baseline.items():
        target=ROOT/rel
        fname=target.name
        suffix=target.suffix
        saved=B/fname if suffix in ('.glb','.blend') else B/'files'/rel
        if suffix in ['.glb','.blend']:src=W/tag/fname
        elif suffix=='.png':src=W/'look'/'covers'/fname
        elif suffix in ['.dll','.pdb'] and fname.startswith('Afterglow.'):src=NATIVE/fname
        else:raise RuntimeError(rel)
        entries.append((src,target,saved,sha))
    assert len(entries)==18
    page=ROOT/'dist/index.html'
    assert page.is_file()
    old=B/'files/dist/index.html'
    extra=check_web(WEB/'index.html',page)
    if not old.is_file():
        old.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(page,old)
    entries.append((WEB/'index.html',page,old,digest(old)))
    return entries,extra

def check(tag):
    for who in ['mr-color','ms-color']:
        name='Mr. Color' if who.startswith('mr')else'Ms. Color'
        assert 'PASS '+name in (W/'test'/('native_'+tag+'.log')).read_text(encoding='utf8',errors='replace')
        report=(W/'test'/('verify_'+tag+'_'+who+'.txt')).read_text(encoding='utf8',errors='replace')
        assert 'Mesh errors mm' in report and 'AssertionError' not in report and 'PASS '+who in report
        assert (W/tag/(who+'.blend')).stat().st_size>100000000
        assert (W/tag/(who+'.glb')).stat().st_size>100000000

def install(tag,mode):
    check(tag)
    entries,new=mapping(tag)
    dispatch=[];requested={};sources={}
    for src,dst,backup,old in entries:
        for path in [src,dst,backup]:validate(path)
        if backup not in sources:sources[backup]=digest(backup)
        if sources[backup]!=old:raise RuntimeError('Baseline backup mismatch '+str(backup))
        if src not in sources:sources[src]=digest(src)
        target=sources[src]
        real=digest(dst)
        if real not in [old,target]:raise RuntimeError('New local edits. Preserving '+str(dst))
        if mode=='restore':src,backup,target,old=backup,src,old,target
        requested[dst.relative_to(ROOT).as_posix()]=target
        if real==target:continue
        temporary=dst.with_name(dst.name+'.color-studio-tmp')
        if temporary.exists():raise RuntimeError('Unexpected staged file '+str(temporary))
        dispatch.append((src,dst,backup,temporary,real,target))
    print('Validated',len(entries),'targets and backups.',len(dispatch),'updates.',len(new),'new hashed chunks.',flush=True)
    if mode=='verify':
        if dispatch or new:raise ValueError('Installation does not match approved masters')
        assert json.loads(MANIFEST.read_text())==requested
        return
    if mode=='check':return
    touched=[];staged=[]
    try:
        if mode!='restore':
            for src,dst in new:
                with dst.open('xb')as out,src.open('rb') as data:shutil.copyfileobj(data,out)
                assert digest(dst)==digest(src)
        for src,dst,backup,tmp,old,target in dispatch:
            staged.append(tmp)
            shutil.copy2(src,tmp)
            if digest(tmp)!=target:raise RuntimeError('Staging failed '+str(tmp))
        for src,dst,backup,tmp,old,target in dispatch:
            if digest(dst)!=old:raise RuntimeError('Local file changed '+str(dst))
            os.replace(tmp,dst)
            touched.append((dst,backup,tmp,old,target))
        for rel,value in requested.items():
            if digest(ROOT/rel)!=value:raise RuntimeError('Bad read-back '+rel)
            print('verified',rel,value[:14],flush=True)
        if mode=='install':MANIFEST.write_text(json.dumps(requested,indent=2)+'\n')
    except BaseException:
        for path,saved,tmp,old,target in reversed(touched):
            if digest(path)==target:
                shutil.copy2(saved,tmp)
                os.replace(tmp,path)
                assert digest(path)==old
        raise
    finally:
        for tmp in staged:
            if tmp.exists():tmp.unlink()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['check','install','verify','restore'])
    p.add_argument('--tag',default='master')
    args=p.parse_args()
    install(args.tag,args.mode)

