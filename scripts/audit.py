import argparse,csv
from pathlib import Path
from collections import Counter
import yaml
p=argparse.ArgumentParser();p.add_argument('--data',default='dataset');a=p.parse_args();root=Path(a.data);names=yaml.safe_load((root/'data.yaml').read_text())['names'];rows=[]
for split in ['train','valid','test']:
    images={x.stem:x for x in (root/split/'images').iterdir() if x.suffix.lower() in ['.jpg','.jpeg','.png','.webp']};labels={x.stem:x for x in (root/split/'labels').glob('*.txt')};counts=Counter()
    for stem in images.keys()|labels.keys():
        if stem not in labels or stem not in images:rows.append([split,stem,'missing pair']);continue
        lines=labels[stem].read_text().splitlines()
        if not any(l.strip() for l in lines):rows.append([split,stem,'empty: review manually'])
        for line in lines:
            if not line.strip():continue
            try:
                c,x,y,w,h=map(float,line.split());assert c.is_integer() and 0<=c<len(names) and 0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1;counts[int(c)]+=1
            except (ValueError,AssertionError):rows.append([split,stem,'invalid annotation'])
    print(split,len(images),'images',dict((names[i],n) for i,n in sorted(counts.items())))
with open('audit.csv','w',newline='') as f: w=csv.writer(f);w.writerow(['split','image','issue']);w.writerows(rows)
print('Review audit.csv; no images or labels changed.')
