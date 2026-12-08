import argparse, zipfile, shutil
from pathlib import Path, PurePosixPath
import yaml
p=argparse.ArgumentParser();p.add_argument('zip');p.add_argument('--out',default='dataset');a=p.parse_args();root=Path(a.out).resolve();root.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(a.zip) as z:
    for item in z.infolist():
        rel=PurePosixPath(item.filename.replace('\\','/'))
        if rel.is_absolute() or '..' in rel.parts or ':' in str(rel): raise ValueError('Unsafe ZIP path')
        target=root.joinpath(*rel.parts)
        if item.is_dir(): target.mkdir(parents=True,exist_ok=True);continue
        if target.suffix=='.cache':continue
        target.parent.mkdir(parents=True,exist_ok=True)
        with z.open(item) as src,target.open('wb') as dst: shutil.copyfileobj(src,dst)
y=root/'data.yaml';data=yaml.safe_load(y.read_text());data.update(path=str(root),train='train/images',val='valid/images',test='test/images');y.write_text(yaml.safe_dump(data,sort_keys=False));print(root)
