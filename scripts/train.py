import argparse
from ultralytics import YOLO
p=argparse.ArgumentParser();p.add_argument('--data',default='dataset/data.yaml');p.add_argument('--weights',default='yolov8n.pt');p.add_argument('--device',default='0');p.add_argument('--epochs',type=int,default=50);p.add_argument('--project',default='runs');a=p.parse_args();YOLO(a.weights).train(data=a.data,epochs=a.epochs,imgsz=640,batch=16,device=a.device,workers=2,optimizer='AdamW',lr0=.001,patience=10,project=a.project,name='fruit',save_period=5,plots=True)
