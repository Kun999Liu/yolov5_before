import glob
import os
import time

import cv2
import numpy as np
import torch

from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import set_logging, check_img_size
from utils.plots import colors, plot_one_box
from utils.torch_utils import select_device, load_classifier, time_sync
from utils.utils import read_img, readTifPading, writeTif
from utils.general import check_img_size, check_requirements, check_imshow, non_max_suppression, apply_classifier, \
    scale_coords, xyxy2xywh, strip_optimizer, set_logging, increment_path, save_one_box

# 参数定义
clipSize = 416 #裁剪大小
# imgDir = r'.\input\test/*.tif'#检测输入路径文件夹
imgDir = r'test/*.tif'
#imgDir = 'G:\风电场影像_样本标注数据20220510\邱渠一四五风电场/*.img'#文件
device = '0'
weights = r'runs/train/exp3/weights/last.pt'#权重文件路径
save_path = r'output\4bandACAfter1129\ImageData/'  # 检测结果输出文件夹
save_conf = 0.4
line_thickness = 4
conf_thres = 0.4 #置信度阈值
iou_thres = 0.5 #交并比阈值
classes = None
max_det = 10000
agnostic_nms = True
hide_conf = False
hide_labels = False
Object_num = 0
channels = 4 # 通道数


def toBatchImg(imgs,img_size,stride):
    # Letterbox
    img0 = imgs.copy()
    # Padded resize
    img = letterbox(img0, img_size, stride=stride)[0] #1024x1024x4

    # Convert
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, to 3x416x416  ----4x1024x1024
    img = np.ascontiguousarray(img)

    return img, img0

def detectImg(img,img_size):
    classify = False

    # global imgHeight

    if classify:
        modelc = load_classifier(name='resnet101', n=2)  # initialize
        modelc.load_state_dict(torch.load('weights/resnet101.pt', map_location=device)['model']).to(
            device).eval()
    img, im0 = toBatchImg(img,img_size,stride)
    img = torch.from_numpy(img).to(device)#数组转张量形式
    img = img.half() if half else img.float()  # uint8 to fp16/32
    img /= 255.0  # 0 - 255 to 0.0 - 1.0

    im0 = im0[:, :, :3]#取三个波段

    if img.ndimension() == 3:
        img = img.unsqueeze(0)
    # Inference
    t1 = time_sync()
    pred = model(img, augment=False)[0]
    # Apply NMS
    pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms,
                               max_det=max_det)
    # Apply Classifier
    if classify:
        pred = apply_classifier(pred, modelc, img, im0)


    # Process detections
    for i, det in enumerate(pred):  # detections per image
        gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
        if len(det):
            objectNum.append(len(det))  # 记录检测到的目标数量
            # Rescale boxes from img_size to im0 size
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round() #将img大小缩放到im0的大小
            s = ''
            # Print results
            for c in det[:, -1].unique():
                n = (det[:, -1] == c).sum()  # detections per class
                s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "  # add to string

            # Write results
            for *xyxy, conf, cls in reversed(det):
                xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(
                    -1).tolist()  # normalized xywh
                line = (cls, *xywh, conf) if save_conf else (cls, *xywh)  # label format
                c = int(cls)  # integer class
                label = None if hide_labels else (
                    names[c] if hide_conf else f'{names[c]} {conf:.2f}')

                # 取前3个通道保存
                # im0 = np.round(im0).astype('uint8')  # 必须是uint8才能显示框

                im0 = np.ascontiguousarray(im0)
                im0 = plot_one_box(xyxy, im0, label=label, color=colors(c, True),
                             line_thickness=line_thickness)
                #将预测位置信息xywh写入对应的txt结果文件内
                txt_label = open(txt_label_path, "a+")
                txt_label.write(str(c) + ' '
                                + str(conf.item()) + ' '
                                + str(xywh[0]) + ' '
                                + str(xywh[1]) + ' '
                                + str(xywh[2]) + ' '
                                + str(xywh[3]) + ' '
                                + '\n')
                txt_label.close()


    # h,w,c = im0.shape
    # padingSize = 4
    # padingV = np.zeros((h,padingSize,c))
    # padingH = np.zeros((padingSize,w+pading                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         Size,c))
    # imgV1 = np.concatenate((im0,padingV),axis=1)
    # imgHeight = np.concatenate((imgV1,padingH),axis=0)

    return im0
    # return imgHeight, Object_num

if __name__ == '__main__':
    #创建两个文件夹分别存放预测画框图像及对应的预测框结果信息
    img_pre = save_path + '\\imgPre'
    label_pre = save_path + '\\labelPre'
    if not os.path.exists(img_pre):
        os.makedirs(img_pre)
    if not os.path.exists(label_pre):
        os.makedirs(label_pre)

    imgH =None
    imgV =None
    # 模型初始化
    # Initialize
    set_logging()
    device = select_device(device)
    half = device.type != 'cpu'  # half precision only supported on CUDA

    # Load model
    model = attempt_load(weights, map_location=device)  # load FP32 model
    stride = int(model.stride.max())  # model stride
    names = model.module.names if hasattr(model, 'module') else model.names  # get class names
    if half:
        model.half()  # to FP16
    # Run inference
    if device.type != 'cpu':
        model(torch.zeros(1, channels, clipSize, clipSize).to(device).type_as(next(model.parameters())))  # run once

    # 读取遥感影像
    for imgPath in glob.glob(imgDir):
        objectNum = []  # 存放检测到的目标数量
        im_width,im_height,im_bands,projection, geotrans, im_data = readTifPading(imgPath,clipSize = clipSize)
        imgName = os.path.basename(imgPath)
        txt_label_path = label_pre + "\\" + imgName.replace(".tif", ".txt")#预测标签存放路径
        if os.path.exists(txt_label_path):
            os.remove(txt_label_path)
        txt_label = open(txt_label_path, "a+")
        txt_label.close()

        BigImg = im_data
        # 裁剪影像
        t0 = time.time()
        heightI = int(im_height / clipSize)
        widthI = int(im_width / clipSize)
        fristV = True
        for ih in range(heightI):
            imgH = None
            fristH = True
            print("行块："+str(ih))
            for iw in range(widthI):
                img = BigImg[ih*clipSize:(ih+1)*clipSize,iw*clipSize:(iw+1)*clipSize,:] #1024x1024x4

                # 预测目标
                imgClip = detectImg(img, clipSize) #1024x1024x3
                #Obj_num.append(Object_num)
                if fristH == True:
                    imgH = imgClip
                    fristH = False
                else:
                    imgH = np.concatenate((imgH,imgClip),axis=1)

            if fristV == True:
                imgV = imgH
                fristV = False
            else:
                imgV = np.concatenate((imgV,imgH),axis=0)
        img_Name = imgName.split('—')[0]
        imgV = np.transpose(imgV,(2,0,1))
        writeTif(os.path.join(img_pre,img_Name+'.tif'), projection, geotrans, imgV)
        #打印图像形状
        #print(imgV.shape)


        # cv2.imwrite(save_path, imgResult)
        print("该图像%s检测到的目标个数是:%s" %(imgPath, np.sum(objectNum)))
        t1 = time.time()
        # Print time (inference + NMS)
        print(f' ({t1 - t0:.3f}s)')



