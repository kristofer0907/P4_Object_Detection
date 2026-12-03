import xml.etree.ElementTree as ET
import numpy as np




def read_content(xml_file:str):
    """Return boxes with boxes as an (K,4) array of 
    [x1,y1,x2,y2] in original pixels"""
    tree = ET.parse(xml_file)
    root = tree.getroot()
    filename = root.find("filename").text
    boxes = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        boxes.append([float(bb.find(t).text) for t in ("xmin","ymin","xmax","ymax")])
    return np.array(boxes,dtype=np.float32).reshape(-1,4)


    list_with_all_boxes = []



#/dtu/datasets1/02516/potholes

#<potholesxxx.png>
#<size>
    #<width>
    #<height>
    #<depth>
#<object>
#   <pothole>
#



# File:
# Folder:
