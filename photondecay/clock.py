"""Read native photon counts and physically recorded gate tags from exact originals."""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

from .values import InputError


TICK_NS=.25
FIELDS=(5,7,7,7,7,16,3)
CELL_COUNT=sum(FIELDS)+2
SYNC=61940
LOW=3072
HIGH=56112
FIDUCIALS=(53600,49688,45700,42617)
ROLES=("sample","dark","impulse","mixture","independent","first photon","cadence","detector support or calibration")


def native_plane(frame):
    if frame.original is None:
        raise InputError("An exact original 16-bit PNG or TIFF is required for photon measurements.")
    with Image.open(BytesIO(frame.original)) as source:
        image=ImageOps.exif_transpose(source)
        if source.format not in ("PNG","TIFF") or image.mode not in ("I;16","I;16L","I;16B","I;16N","I"):
            raise InputError("Photon operations require true unsigned 16-bit monochrome PNG or TIFF.")
        values=np.array(image,dtype=np.int64)
    if values.ndim!=2 or values.shape!=frame.shape or np.min(values)<0 or np.max(values)>65535:
        raise InputError("The stored native photon grid differs from the original image dimensions or count limits.")
    return values


def encode(fields):
    marks=[]
    for value,width in zip(fields,FIELDS,strict=True):
        if not 0<=int(value)<2**width:
            raise ValueError("A gate card field exceeds its physical code capacity.")
        marks.extend((int(value)>>shift)&1 for shift in range(width))
    return marks+[sum(marks[::2])%2,sum(marks[1::2])%2]


def get_marks(native,valid,code):
    pixels=np.argwhere((native==code)&valid)
    if not 8<=len(pixels)<=180:
        raise InputError("The native detector card or geometry mark is missing or ambiguous.")
    return pixels


def centre(points,label):
    if not 8<=len(points)<=100 or np.ptp(points,axis=0).max()>12:
        raise InputError(f"The original {label} must be supported as one native marker.")
    y,x=points.mean(axis=0)
    return float(x),float(y)


def header(native,valid):
    h=min(native.shape[0],15)
    hits=get_marks(native[:h],valid[:h],SYNC)
    split=(hits[:,1].max()+hits[:,1].min())/2
    left=centre(hits[hits[:,1]<split],"left gate stop")
    right=centre(hits[hits[:,1]>split],"right gate stop")
    if abs(left[1]-right[1])>1 or (right[0]-left[0])/(CELL_COUNT+1)<4:
        raise InputError("The physically recorded gate card marks are too close or misaligned.")
    bits=[]
    cells=[]
    for index in range(1,CELL_COUNT+1):
        at=index/(CELL_COUNT+1)
        x,y=(round(a+(b-a)*at) for a,b in zip(left,right,strict=True))
        box=np.s_[y-1:y+2,x-1:x+2]
        if not valid[box].all():
            raise InputError(f"The original coverage excludes timing code cell {index}.")
        value=int(np.median(native[box]))
        if value not in (LOW,HIGH):
            raise InputError(f"Original timing code cell {index} has an unrecognised native count.")
        bit=int(value==HIGH)
        bits.append(bit)
        cells.append({"cell":index,"source_x":x,"source_y":y,"native_dn":value,"bit":bit})
    fields=[]
    cursor=0
    for width in FIELDS:
        fields.append(sum(bit<<place for place,bit in enumerate(bits[cursor:cursor+width])))
        cursor+=width
    if encode(fields)!=bits:
        raise InputError("The gate card parity on the original does not agree.")
    scan,order,left,right,duration,resets,role=fields
    if not (scan and left<right<=duration and resets):
        raise InputError("Original gate metadata has invalid visit, timing or reset counts.")
    return fields,tuple(cells)


def native_bounds(native,valid):
    points=[centre(get_marks(native,valid,code),name) for code,name in
            zip(FIDUCIALS,("top-left detector mark","top-right detector mark","bottom-left detector mark","bottom-right detector mark"),strict=True)]
    ul,ur,bl,br=points
    if max(abs(ul[0]-bl[0]),abs(ur[0]-br[0]),abs(ul[1]-ur[1]),abs(bl[1]-br[1]))>.75:
        raise InputError("The four original fiducials do not define an aligned detector grid.")
    bounds=(round(ul[0])+4,round(ul[1])+4,round(ur[0])-3,round(bl[1])-1)
    x0,y0,x1,y1=bounds
    if not (0<=x0<x1<=native.shape[1] and 16<=x1-x0<=900 and 0<=y0<y1<=native.shape[0] and 12<=y1-y0<=700):
        raise InputError("The original timing acquisition geometry is outside the supported grid.")
    return bounds


@dataclass(frozen=True)
class Clock:
    visit: int
    order: int
    first_tick: int
    stop_tick: int
    period_tick: int
    resets: int
    role: int
    cells: tuple
    bounds: tuple

    @property
    def window(self):
        return self.first_tick*TICK_NS,self.stop_tick*TICK_NS

    @property
    def period(self):
        return self.period_tick*TICK_NS

    def public(self):
        return {"visit":self.visit,"capture_sequence":self.order,"gate_open_ns":self.window[0],
                "gate_close_ns":self.window[1],"period_ns":self.period,"recorded_resets":self.resets,
                "acquisition_role":ROLES[self.role],"detector_bounds":list(self.bounds),"parity_verified":True}


@dataclass(frozen=True)
class Exposure:
    source: object
    clock: Clock
    counts: np.ndarray
    support: np.ndarray

    @classmethod
    def read(cls,source):
        native=native_plane(source)
        items,cells=header(native,source.valid)
        bounds=native_bounds(native,source.valid)
        clock=Clock(*items,cells,bounds)
        x0,y0,x1,y1=bounds
        sl=np.s_[y0:y1,x0:x1]
        body=native[sl]
        observed=source.valid[sl]&(body<65535)
        return cls(source,clock,body,observed)

    def payload(self):
        return self.clock.public()|{"native_name":self.source.metadata.original_name,
                                    "raw_sha256":self.source.metadata.original_sha256,
                                    "support_sha256":self.source.metadata.support_sha256,
                                    "synthetic":self.source.metadata.synthetic}


def inspect_clock(frame,options):
    exposure=Exposure.read(frame)
    outline=np.zeros(frame.shape,dtype=bool)
    for mark in exposure.clock.cells:
        x,y=mark["source_x"],mark["source_y"]
        outline[y-1:y+2,x-1:x+2]=True
    body=native_plane(frame)
    return {"statistics":exposure.clock.public(),
            "original_clock_cells":list(exposure.clock.cells),"legend":"Original pixel tags record delay gate, reset count, visit, and capture sequence."}, \
           {"main":body.astype(float),"support":frame.valid,"selection":outline}
