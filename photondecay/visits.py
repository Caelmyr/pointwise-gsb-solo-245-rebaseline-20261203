"""Group independently encoded photon count exposures and inspect actual time support."""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from .clock import Exposure
from .values import InputError, finite_list, integer, rounded, value_range


MAX_EXPOSURES=96
MAX_WORKING_ORIGINAL_PIXELS=12_000_000


@dataclass(frozen=True)
class Sweep:
    frames: tuple
    first: np.ndarray
    stop: np.ndarray
    counts: np.ndarray
    supported: np.ndarray

    @classmethod
    def read(cls,frames):
        readiness=tuple(Exposure.read(frame) for frame in frames)
        if not 3<=len(readiness)<=MAX_EXPOSURES:
            raise InputError("Choose an original visit containing three to ninety-six gate exposures.")
        original=readiness[0].clock
        sequence=sorted(readiness,key=lambda exposure:(exposure.clock.first_tick,exposure.clock.order))
        keys=(original.visit,original.role,original.period_tick,original.bounds)
        for frame in sequence:
            stamp=frame.clock
            if (stamp.visit,stamp.role,stamp.period_tick,stamp.bounds)!=keys:
                raise InputError("One acquisition visit must show the same original role, geometry and cycle time.")
        orders=[item.clock.order for item in sequence]
        bounds=[item.clock.window for item in sequence]
        if len(set(orders))!=len(orders) or len(set(bounds))!=len(bounds):
            raise InputError("This original visit claims the same gate or frame sequence more than once.")
        start,end=np.asarray(bounds).T
        return cls(tuple(sequence),start,end,np.stack([entry.counts for entry in sequence]).astype(float),
                   np.stack([entry.support for entry in sequence]))

    @property
    def visit(self):
        return self.frames[0].clock.visit

    @property
    def period(self):
        return self.frames[0].clock.period

    @property
    def body_shape(self):
        return self.counts.shape[1:]

    @property
    def shape(self):
        return self.frames[0].source.shape

    @property
    def bounds(self):
        return self.frames[0].clock.bounds

    @property
    def midpoints(self):
        return (self.first+self.stop)*.5

    @property
    def widths(self):
        return self.stop-self.first

    def coordinate(self,options,prefix=""):
        x0,y0,x1,y1=self.bounds
        x=integer(options.get(prefix+"x",min(x0+52,x1-1)),prefix+"native detector column",x0,x1-1)
        y=integer(options.get(prefix+"y",min(y0+10,y1-1)),prefix+"native detector row",y0,y1-1)
        return x-x0,y-y0

    def native_xy(self,x,y):
        return [x+self.bounds[0],y+self.bounds[1]]

    def row(self,x,y):
        output=[]
        for index,frame in enumerate(self.frames):
            output.append(frame.payload()|{"counts":int(self.counts[index,y,x]) if self.supported[index,y,x] else None,
                                           "source_xy":self.native_xy(x,y),"gate_measured":bool(self.supported[index,y,x])})
        return output

    def fit_window(self,options,default=1.5):
        first=value_range(options.get("fit_start_ns",default),"First retained delay",0,self.period)
        last=value_range(options.get("fit_stop_ns",self.period),"Last retained delay",first,self.period)
        use=(self.first>=first)&(self.stop<=last)
        if int(use.sum())<4:
            raise InputError("The chosen temporal range retains fewer than four actual recorded gates.")
        return use

    def complete_cycle(self):
        return bool(self.first[0]==0 and self.stop[-1]==self.period and np.allclose(self.stop[:-1],self.first[1:],atol=1e-10))

    def original(self,name,options=None):
        x0,y0,x1,y1=self.bounds
        data=np.asarray(name)
        if data.shape!=self.body_shape:
            raise RuntimeError("A photon result must keep its native detector grid.")
        plane=np.full(self.shape,options,dtype=data.dtype)
        plane[y0:y1,x0:x1]=data
        return plane

    def base(self,x=None,y=None):
        included=np.any(self.supported,axis=0)
        original=np.sum(np.where(self.supported,self.counts,0),axis=0)
        result={"main":self.original(original,np.nan),"support":self.original(included,False)}
        if x is not None:
            marks=np.zeros(self.body_shape,dtype=bool)
            marks[max(0,y-1):y+2,max(0,x-1):x+2]=True
            result["selection"]=self.original(marks,False)
        return result


def with_original(store,handle):
    frame=store.load_frame(handle)
    _,original=store.original_media(handle)
    return replace(frame,original=original)


def split_visits(frames):
    by_visit=defaultdict(list)
    for frame in frames:
        by_visit[Exposure.read(frame).clock.visit].append(frame)
    if len(by_visit)!=2:
        raise InputError("Choose two distinct visits decoded from the original gate cards.")
    left,right=[Sweep.read(group) for group in by_visit.values()]
    if left.shape!=right.shape or left.bounds!=right.bounds:
        raise InputError("The two recorded visits do not share a native detector grid.")
    return left,right


def source_index(store,workspace):
    stack=defaultdict(list)
    rejected=[]
    for handle in store.list_captures(workspace):
        try:
            stamped=Exposure.read(with_original(store,handle)).clock
        except InputError as error:
            rejected.append({"capture":handle.id,"reason":str(error)})
        else:
            stack[stamped.visit].append((stamped,handle))
    groups=[]
    for serial,members in sorted(stack.items()):
        gates=sorted(members,key=lambda pair:pair[0].order)
        stamp,handle=gates[0]
        groups.append({"id":serial,"name":handle.measurement.name.split(" · ")[0],
                       "role":stamp.public()["acquisition_role"],"count":len(gates),"period_ns":stamp.period,
                       "members":[row.id for _,row in gates]})
    return {"scans":groups,"excluded":rejected}


def clinic_support(frames,options):
    sweep=Sweep.read(frames)
    supported=sweep.supported.sum(axis=0)
    visible=supported>0
    whole=supported==len(sweep.frames)
    body={"main":sweep.original(supported.astype(float),np.nan),"support":sweep.original(visible,False),
          "gaps":sweep.original(~whole,False)}
    return {"statistics":{"visit":sweep.visit,"recorded_gates":len(sweep.frames),"complete_time_tile":sweep.complete_cycle(),
                          "fully_observed_sites":int(whole.sum()),"sites_with_gap":int((~whole).sum()),
                          "sites_with_no_valid_gate":int((~visible).sum()),
                          "earliest_gate_ns":float(sweep.first[0]),"latest_gate_ns":float(sweep.stop[-1])},
            "timing_and_originals":[item.payload() for item in sweep.frames],"legend":"Coverage is counted from actual original and independent mask at each native site."},body


def native_trace(frames,options):
    sweep=Sweep.read(frames)
    x,y=sweep.coordinate(options)
    supported=sweep.supported[:,y,x]
    result=sweep.row(x,y)
    profile={"axis":finite_list(sweep.midpoints,7),"amplitude":[row["counts"] for row in result],
             "axis_label":"Gate centre after trigger (ns)","value_label":"Original counts"}
    return {"statistics":{"native_xy":sweep.native_xy(x,y),"observed_gates":int(supported.sum()),
                          "unobserved_gates":int((~supported).sum())},"native_gates":result,"photon_trace":profile,
            "eligibility":{"eligible":bool(supported.any())},"legend":"Each point retains its actual opening and closing gate. Missing or saturated counts have no value."},sweep.base(x,y)


def background(frames,options):
    sweep=Sweep.read(frames)
    if sweep.frames[0].clock.role!=1:
        raise InputError("Choose an independent source tagged as a dark-field visit.")
    per_gate=sweep.counts/sweep.widths[:,None,None]
    rates=np.where(sweep.supported,per_gate,np.nan)
    mean=np.divide(np.sum(np.where(sweep.supported,rates,0),axis=0),sweep.supported.sum(axis=0),
                   out=np.full(sweep.body_shape,np.nan),where=sweep.supported.any(axis=0))
    supported=np.isfinite(mean)
    x,y=sweep.coordinate(options)
    original=sweep.row(x,y)
    rows=[]
    for index,detail in enumerate(original):
        masks=sweep.supported[index]
        reference=rates[index][masks]
        rows.append(detail|{"valid_dark_sites":int(masks.sum()),"median_dark_rate":rounded(np.median(reference),6) if len(reference) else None})
    return {"statistics":{"native_xy":sweep.native_xy(x,y),"selected_dark_count_rate_ns":rounded(mean[y,x],6),
                          "median_native_dark_rate_ns":rounded(np.nanmedian(mean),6) if supported.any() else None,
                          "dark_gates":len(sweep.frames)},
            "dark_gate_rates":rows,"eligibility":{"eligible":bool(supported[y,x])},
            "legend":"A separately acquired dark shot estimates counts per nanosecond of the actual gate."}, \
           {"main":sweep.original(mean,np.nan),"support":sweep.original(supported,False)}
