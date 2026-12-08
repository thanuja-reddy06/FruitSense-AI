import argparse
from ultralytics import YOLO
p=argparse.ArgumentParser();p.add_argument('--data',default='dataset/data.yaml');p.add_argument('--weights',default='models/best.pt');p.add_argument('--device',default='cpu');a=p.parse_args();m=YOLO(a.weights).val(data=a.data,split='test',device=a.device,plots=True);print(m.results_dict)
