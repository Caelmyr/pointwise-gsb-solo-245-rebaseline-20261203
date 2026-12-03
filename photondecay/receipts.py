"""Read original detector timing receipts independently of the photon gate card."""

from dataclasses import dataclass

import numpy as np

from .clock import Exposure, TICK_NS, native_plane
from .values import InputError


STOP=61517
BASE=40000
STRIDE=811
WIDTHS=(3,6,6,3,1,4)
DIGITS=sum(WIDTHS)+2


def encode_fields(fields):
    marks=[]
    for element,span in zip(fields,WIDTHS,strict=True):
        if not 0<=int(element)<16**span:
            raise ValueError("A detector receipt field lies outside its physically recorded range.")
        marks.extend((int(element)>>4*place)&15 for place in range(span))
    return marks+[sum(marks[::2])%16,sum(marks[1::2])%16]


def literal_digit(value):
    return BASE+value*STRIDE


@dataclass(frozen=True)
class Receipt:
    clock_serial: int
    capture_tick: int
    trigger_tick: int
    trigger_serial: int
    excitation_active: int
    monitor_value: int

    def public(self):
        return {
            "clock_serial":self.clock_serial,
            "absolute_capture_tick":self.capture_tick,
            "absolute_capture_ns":self.capture_tick*TICK_NS,
            "absolute_trigger_tick":self.trigger_tick,
            "absolute_trigger_ns":self.trigger_tick*TICK_NS,
            "trigger_serial":self.trigger_serial,
            "emitter_enabled":bool(self.excitation_active),
            "independent_monitor_code":self.monitor_value,
            "capture_delay_from_receipt_trigger_ns":(self.capture_tick-self.trigger_tick)*TICK_NS,
        }


def draw_receipt(painter,width,row,fields):
    left,right=8,width-9
    for x in (left,right):
        painter.rectangle((x-2,row-1,x+2,row+1),fill=STOP)
    for number,digit in enumerate(encode_fields(fields),1):
        x=round(left+number*(right-left)/(DIGITS+1))
        painter.rectangle((x-1,row-1,x+1,row+1),fill=literal_digit(digit))


def read_receipt(image,mask,bounds):
    bottom=bounds[-1]
    footer=np.argwhere((image[bottom+1:]==STOP)&mask[bottom+1:])
    if not len(footer):
        return None
    if not 18<=len(footer)<=90:
        raise InputError("The independent clock footer stops are incomplete or ambiguous.")
    middle=(footer[:,1].min()+footer[:,1].max())/2
    left,right=[subset.mean(axis=0) for subset in (footer[footer[:,1]<middle],footer[footer[:,1]>middle])]
    if abs(left[0]-right[0])>.65 or (right[1]-left[1])/(DIGITS+1)<4:
        raise InputError("The independent clock footer does not delimit readable original cells.")
    codes=[]
    for place in range(1,DIGITS+1):
        yy,xx=np.rint(left+(place/(DIGITS+1))*(right-left)).astype(int)
        yy+=bottom+1
        selector=np.s_[yy-1:yy+2,xx-1:xx+2]
        if not mask[selector].all():
            raise InputError("A measured footer digit has no original acquisition support.")
        raw=int(np.median(image[selector]))
        magnitude=raw-BASE
        if magnitude<0 or magnitude%STRIDE or magnitude//STRIDE>15:
            raise InputError("The independent clock footer contains an unreadable digit.")
        codes.append(magnitude//STRIDE)
    parts=[]
    cursor=0
    for span in WIDTHS:
        parts.append(sum(code<<4*pos for pos,code in enumerate(codes[cursor:cursor+span])))
        cursor+=span
    if codes!=encode_fields(parts):
        raise InputError("The parity of the independent clock footer does not match.")
    clock,capture,trigger,serial,active,probe=parts
    if not (clock and serial and active in (0,1)):
        raise InputError("The independent clock or trigger receipt is not a valid recorded instrument event.")
    return Receipt(clock,capture,trigger,serial,active,probe)


def audit_receipts(frames,options):
    first=Exposure.read(frames[0])
    events=[]
    missing=[]
    for frame in frames:
        native=native_plane(frame)
        exposure=Exposure.read(frame)
        receipt=read_receipt(native,frame.valid,exposure.clock.bounds)
        if receipt is None:
            missing.append(exposure.payload())
            continue
        events.append(receipt.public()|exposure.payload())
    if not events:
        raise InputError("Choose a visit with an independent absolute timing footer on its original captures.")
    clocks={row["clock_serial"] for row in events}
    if len(clocks)!=1:
        raise InputError("The original independent clocks have different serials. Display them in separate visits.")
    links={}
    for row in events:
        key=row["trigger_serial"]
        identity=(row["absolute_trigger_tick"],row["emitter_enabled"])
        if links.setdefault(key,identity)!=identity:
            raise InputError("Two independent receipts disagree about the same recorded trigger identity.")
    last=None
    recorded=[]
    for key,(tick,active) in sorted(links.items(),key=lambda record:record[1][0]):
        recorded.append({"trigger_serial":key,"true_tick":tick,"true_trigger_ns":tick*TICK_NS,
                         "emitter_enabled":active,"elapsed_since_previous_trigger_ns":(tick-last)*TICK_NS if last is not None else None})
        last=tick
    ordered=sorted(events,key=lambda row:row["absolute_capture_tick"])
    if len({row["absolute_capture_tick"] for row in ordered})!=len(ordered):
        raise InputError("The original visit contains duplicate absolute capture tick receipts.")
    intervals={row["elapsed_since_previous_trigger_ns"] for row in recorded[1:]}
    texture=np.zeros(first.source.shape,dtype=bool)
    texture[first.clock.bounds[-1]+1:]=first.source.valid[first.clock.bounds[-1]+1:]
    return {
        "statistics":{"clock_serial":next(iter(clocks)), "absolute_native_receipts":len(events),
                      "missing_absolute_receipts":len(missing),"distinct_trigger_events":len(recorded),
                      "nonuniform_recorded_intervals":len(intervals)>1},
        "absolute_gate_receipts":ordered,"trigger_events":recorded,"unreceipted_gates":missing,
        "eligibility":{"eligible":not missing},
        "legend":"The independent footer records actual clock ticks and physical emission state. Trigger ownership of a measured late photon is unresolved by this audit."
    },{
        "main":native_plane(first.source).astype(float),"support":first.source.valid,"selection":texture,
    }
