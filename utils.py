import xml.etree.ElementTree as ET
import numpy as np




import xml.etree.ElementTree as ET
import numpy as np

def load_annotation(xml_file):
    """Return (filename, boxes) with boxes as an (K, 4) array of [x1, y1, x2, y2] in original pixels."""
    root = ET.parse(xml_file).getroot()
    filename = root.find("filename").text
    boxes = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        boxes.append([float(bb.find(t).text) for t in ("xmin", "ymin", "xmax", "ymax")])
    return filename, np.array(boxes, dtype=np.float32).reshape(-1, 4)
fn, b = load_annotation("/dtu/datasets1/02516/potholes/annotations/potholes261.xml")
print(fn, b.shape)   # potholes261.png (4, 4)
print(b)
print((b[:, 0] < b[:, 2]).all() and (b[:, 1] < b[:, 3]).all())   # True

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
