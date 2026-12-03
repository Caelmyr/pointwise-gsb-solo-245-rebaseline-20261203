"""Synthetic detector counts, shutter cards and independent masks for inert teaching films."""

from datetime import datetime, timedelta, timezone
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.special import ndtr

from .clock import CELL_COUNT, FIDUCIALS, HIGH, LOW, SYNC, encode
from .frame import from_upload
from .receipts import draw_receipt


TRAINING_SOURCE="photondecay-teaching-plates-v3"
TRAINING_LABEL="PhotonDecay · Synthetic film bench"
X0,Y0,X1,Y1=10,24,247,60
IMAGE_SHAPE=(68,258)
LOCATORS=((6,20),(250,20),(6,61),(250,61))
BASE=24
TRIALS=(
    ("Split lifetime films",1,0,BASE,"split"),
    ("Original impulse response",2,2,BASE,"impulse"),
    ("Covered lifetime return",3,7,BASE,"covered"),
    ("Two component witness",4,3,BASE,"mixture"),
    ("First-photon counts",5,5,BASE,"pileup"),
    ("Independent lifetime baseline",6,4,BASE,"repeat"),
    ("Short trigger period",7,6,30,"period"),
    ("Long trigger period",8,6,37,"period"),
    ("Original dark field",9,1,BASE,"dark"),
    ("Changed lifetime return",10,4,BASE,"changed"),
    ("Original detector irradiance ladder",11,7,7,"transfer"),
    ("Independent detector transfer",12,7,7,"transfer-return"),
)
RESET_COUNT=4000
W=.5
BODY=(Y1-Y0,X1-X0)


def png(image):
    output=BytesIO()
    image.save(output,format="PNG")
    return output.getvalue()


def exp_bins(tau,size):
    axis=np.arange(size+1)*W
    result=-np.diff(np.exp(-axis/tau))
    return result/result.sum()


def gaussian(centre,width,size):
    edges=np.arange(size+1)*W
    b=np.diff(ndtr((edges-centre)/width))
    return b/b.sum()


def delays(name,gate_count):
    short=exp_bins(.82,gate_count)
    long=exp_bins(3.22,gate_count)
    pulse=gaussian(.53,.15,gate_count)
    split=(np.convolve(short,pulse)[:gate_count],np.convolve(long,pulse)[:gate_count])
    if name=="impulse":
        return pulse,pulse
    if name=="mixture":
        return .64*short+.36*long,.29*short+.71*long
    if name=="pileup":
        source=(short*.84,long*.55)
        return tuple(np.exp(-np.r_[0,np.cumsum(one[:-1])])*(-np.expm1(-one)) for one in source)
    if name=="period":
        p=exp_bins(1.30,gate_count)
        rolled=np.roll(p,36%gate_count)
        return rolled,rolled
    if name=="dark":
        return np.zeros(gate_count),np.zeros(gate_count)
    if name=="changed":
        fresh=np.convolve(exp_bins(1.16,gate_count),pulse)[:gate_count]
        return fresh,split[1]
    return split


def card(native,visit,role,total,seq):
    ink=Image.fromarray(native)
    draw=ImageDraw.Draw(ink)
    ends=(6,251)
    for x in ends:
        draw.rectangle((x-2,5,x+2,9),fill=SYNC)
    bits=encode((visit,seq,seq*2,(seq+1)*2,total*2,RESET_COUNT,role))
    for index,flag in enumerate(bits,1):
        x=round(ends[0]+index*(ends[1]-ends[0])/(CELL_COUNT+1))
        draw.rectangle((x-1,6,x+1,8),fill=HIGH if flag else LOW)
    for (x,y),shade in zip(LOCATORS,FIDUCIALS,strict=True):
        draw.rectangle((x-2,y-2,x+2,y+2),fill=shade)
    draw.text((15,11),"SYNTHETIC PHOTON COUNTS",font=ImageFont.load_default(size=9),fill=32000)
    return ink


def image_sample(title,visit,role,count,mode,index):
    left,right=delays(mode,count)
    lattice=np.indices(BODY)
    geom=1+.065*np.cos(lattice[1]*.085)+.038*np.sin(lattice[0]*.26)
    pulse_count=RESET_COUNT if mode=="pileup" else 2400
    points=np.where(lattice[1]<BODY[1]//2,left[index],right[index])*pulse_count*geom
    noise=0 if mode=="pileup" else 3
    rng=np.random.default_rng((22 if mode in ("split","covered") else visit*17)+index*883)
    original=rng.poisson(points+noise).astype(np.uint16)
    if mode=="dark":
        original[6,8:13]+=28
        original[17,:]+=9
    monitor=0
    if mode.startswith("transfer"):
        monitor=(0,175,360,580,890,1210,1560)[index]
        col=lattice[1]
        row=lattice[0]
        illumination=.78+.35*(col>=112)+.052*np.sin(row*.64)+.032*np.sin(col*.61)
        spot=(col>160)&(col<197)&(row>8)&(row<27)
        if mode=="transfer-return":
            illumination=illumination+spot*.28
        true=18+monitor*illumination
        original=np.rint(np.maximum(true+rng.normal(0,4,true.shape),0)).astype(np.uint16)
        original[5,5]=65535 if index==count-1 else original[5,5]

    signal=np.zeros(IMAGE_SHAPE,dtype=np.uint16)
    signal[Y0:Y1,X0:X1]=original
    photo=card(signal,visit,role,count,index)
    if mode.startswith("transfer") or mode=="period":
        tick=900+visit*1700+index*180
        draw_receipt(ImageDraw.Draw(photo),IMAGE_SHAPE[1],65,(512+visit,tick+2*index,tick,1+index,1,monitor))

    valid=np.ones(IMAGE_SHAPE,dtype=np.uint8)*255
    if mode=="covered" and index in (5,8,12,16):
        valid[29:42,47:72]=0
    stamp=datetime(2026,11,20,8,0,tzinfo=timezone.utc)+timedelta(minutes=visit*5,seconds=index)
    meta={"name":f"{title} · gate {index+1:02d}","captured_at":stamp.isoformat(),"mm_per_pixel":.1,
          "specimen_kind":"impulse-reference" if role==2 else "dark-field" if role==1 else "photon-gate",
          "specimen_part":"return" if role==4 else "reference" if role in (1,2) else "sample",
          "orientation":"upright","light_mode":"unrecorded","instrument":"Synthetic photon detector",
          "notes":"Simulation of inert photoluminescent films. Detector counts and support are separate originals."}
    return from_upload(png(photo),meta,png(Image.fromarray(valid)),source_name=f"SYNTH-PH-{visit:02d}-{index:02d}.png",
                       support_name=f"SYNTH-PH-{visit:02d}-{index:02d}-support.png",synthetic=True)


def survey_frames():
    return [image_sample(*record,index) for record in TRIALS for index in range(record[3])]
