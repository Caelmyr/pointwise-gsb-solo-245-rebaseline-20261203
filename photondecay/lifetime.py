"""Fit positive lifetime and component images against actual detector gates."""

from dataclasses import dataclass

import numpy as np

from .values import InputError, finite_list, integer, rounded, value_range
from .visits import Sweep, split_visits


@dataclass(frozen=True)
class DetectorWindow:
    left: int
    right: int
    top: int
    bottom: int

    @classmethod
    def read(cls,sweep,options):
        x0,y0,x1,y1=sweep.bounds
        form={
            "left_px":(x0,x0,x1-1),"right_px":(x1,x0+1,x1),
            "top_px":(y0,y0,y1-1),"bottom_px":(y1,y0+1,y1),
        }
        left,right,top,bottom=[integer(options.get(key,default),key.replace("_"," "),lower,upper)
                               for key,(default,lower,upper) in form.items()]
        if not (left<right and top<bottom):
            raise InputError("The native analysis window needs a positive width and height.")
        if (right-left)*(bottom-top)>10000:
            raise InputError("Select at most 10,000 actual detector sites for one lifetime reconstruction.")
        return cls(left-x0,right-x0,top-y0,bottom-y0)

    @property
    def sl(self):
        return np.s_[self.top:self.bottom,self.left:self.right]

    def spread(self,sweep,array,fill):
        plane=np.full(sweep.body_shape,fill,dtype=array.dtype)
        plane[self.sl]=array
        return sweep.original(plane,fill)

    def box(self,sweep):
        return [self.left+sweep.bounds[0],self.top+sweep.bounds[1],
                self.right+sweep.bounds[0],self.bottom+sweep.bounds[1]]


def dark_level(options):
    return value_range(options.get("dark_rate_counts_per_ns",6),"Background counts per ns",0,8000)


def net_counts(sweep,options):
    return sweep.counts-sweep.widths[:,None,None]*dark_level(options)


def exponential(first,stop,taus):
    tau=np.atleast_1d(taus).astype(float)[:,None]
    return np.exp(-first/tau)*(-np.expm1(-(stop-first)/tau))


@dataclass(frozen=True)
class Fit:
    tau: np.ndarray
    magnitude: np.ndarray
    relative_residual: np.ndarray
    valid: np.ndarray


def search_bank(sweep,settings,gates,impulse=None):
    lo=value_range(settings.get("minimum_lifetime_ns",.20),"Minimum lifetime (ns)",.05,45)
    hi=value_range(settings.get("maximum_lifetime_ns",10.),"Maximum lifetime (ns)",lo,60)
    if hi<=lo:
        raise InputError("Choose a maximum lifetime larger than the minimum.")
    coarse=np.geomspace(lo,hi,142)
    response=exponential(sweep.first,sweep.stop,coarse)
    if impulse is not None:
        response=np.stack([np.convolve(curve,impulse)[:len(sweep.first)] for curve in response])
    return coarse,response[:,gates]


def fit_bank(matrix,mask,taus,basis,floor=35):
    values=np.asarray(matrix,dtype=float)
    qualified=np.asarray(mask,dtype=bool).all(axis=0)
    dims=values.shape[1:]
    flat=values.reshape(len(basis[0]),-1)
    norm=np.linalg.norm(basis,axis=1)
    matched=basis/norm[:,None]
    selected=np.flatnonzero(qualified.reshape(-1)&(np.sum(np.maximum(flat,0),axis=0)>=floor))
    best=np.full(flat.shape[1],np.nan)
    source=np.full_like(best,np.nan)
    departure=np.full_like(best,np.nan)
    for group in np.array_split(selected,max(1,int(np.ceil(len(selected)/1500)))):
        if not len(group):
            continue
        held=flat[:,group]
        evidence=matched@held
        index=np.argmax(evidence,axis=0)
        peak=np.maximum(evidence[index,np.arange(len(index))],0)
        sums=np.sum(held**2,axis=0)
        best[group]=taus[index]
        source[group]=peak/norm[index]
        departure[group]=np.sqrt(np.maximum(sums-peak**2,0)/np.maximum(sums,1))
    portion=np.isfinite(best.reshape(dims))
    return Fit(best.reshape(dims),source.reshape(dims),departure.reshape(dims),portion)


def one_position(sweep,x,y,params,impulse=None,start=1.5):
    gates=sweep.fit_window(params,start)
    taus,basis=search_bank(sweep,params,gates,impulse)
    original=net_counts(sweep,params)[:,y,x]
    floor=value_range(params.get("minimum_total_counts",35),"Minimum accepted photon total",0,300000)
    result=fit_bank(original[gates,None],sweep.supported[gates,y,x,None],taus,basis,floor)
    return {"native_xy":sweep.native_xy(x,y),"lifetime_ns":rounded(result.tau[0],7),
            "magnitude":rounded(result.magnitude[0],6),"relative_residual":rounded(result.relative_residual[0],7),
            "gates_used":int(gates.sum()),"gates_observed":int(sweep.supported[gates,y,x].sum()),
            "first_fitted_gate_ns":float(sweep.first[gates][0]),"last_fitted_gate_ns":float(sweep.stop[gates][-1])}


def local_profile(sweep,x,y,settings,fit,impulse=None):
    row=net_counts(sweep,settings)[:,y,x]
    target=fit["lifetime_ns"]
    levels=None
    if target is not None:
        prediction=exponential(sweep.first,sweep.stop,[target])[0]
        if impulse is not None:
            prediction=np.convolve(prediction,impulse)[:len(row)]
        fitted=(sweep.first>=fit["first_fitted_gate_ns"])&(sweep.stop<=fit["last_fitted_gate_ns"])
        levels=finite_list(np.where(fitted,prediction*fit["magnitude"],np.nan),6)
    result={"axis":finite_list(sweep.midpoints,7),
            "amplitude":finite_list(np.where(sweep.supported[:,y,x],row,np.nan),6),
            "axis_label":"Gate centre after trigger (ns)","value_label":"Background-corrected counts"}
    if levels is not None:
        result.update(reference_amplitude=levels,reference_label="Fitted curve")
    return result


def apparent_lifetime(frames,options):
    sweep=Sweep.read(frames)
    bounds=DetectorWindow.read(sweep,options)
    x,y=sweep.coordinate(options)
    if not bounds.left<=x<bounds.right or not bounds.top<=y<bounds.bottom:
        raise InputError("Select a native point inside the requested lifetime region.")
    window=sweep.fit_window(options)
    candidates,bases=search_bank(sweep,options,window)
    min_counts=value_range(options.get("minimum_total_counts",35),"Minimum accepted photon total",0,300000)
    values=net_counts(sweep,options)[window]
    prepared=fit_bank(values[:,bounds.sl[0],bounds.sl[1]],
                      sweep.supported[window][:,bounds.sl[0],bounds.sl[1]],candidates,bases,min_counts)
    selected=one_position(sweep,x,y,options)
    supported=int(prepared.valid.sum())
    if supported:
        low,high=np.percentile(prepared.tau[prepared.valid],[10,90])
    else:
        low,high=None,None
    return {"statistics":selected|{"native_sites_fitted":supported,"missing_sites":int(prepared.valid.size-supported),
                                   "10th_percentile_ns":rounded(low,6),"90th_percentile_ns":rounded(high,6)},
            "source_roi":bounds.box(sweep),"photon_trace":local_profile(sweep,x,y,options,selected),
            "eligibility":{"eligible":selected["lifetime_ns"] is not None},
            "legend":"Single decay fit is integrated across each real shutter gate. A gap in the retained native window excludes that site."}, \
            {"main":bounds.spread(sweep,prepared.tau,np.nan),"support":bounds.spread(sweep,prepared.valid,False),
             "fit_residual":bounds.spread(sweep,prepared.relative_residual,np.nan)}


def pair_uniform(left,right):
    separation=left.widths[0]
    if not (left.complete_cycle() and right.complete_cycle() and
            np.array_equal(left.first,right.first) and np.array_equal(left.stop,right.stop) and
            np.allclose(left.widths,separation)):
        raise InputError("Instrument convolution uses independent visits recorded on the same complete uniform gate lattice.")


def measured_impulse(reference,options):
    x,y=reference.coordinate(options,"impulse_")
    observed=reference.supported[:,y,x]
    if not observed.all():
        raise InputError("At least one original impulse gate is unavailable at this reference pixel.")
    response=np.maximum(net_counts(reference,options)[:,y,x],0)
    total=float(response.sum())
    if total<40:
        raise InputError("Select a real impulse witness with at least forty background-corrected counts.")
    return response/total,x,y


def response_calibration(frames,options):
    left,right=split_visits(frames)
    sel=[visit for visit in (left,right) if visit.frames[0].clock.role==2]
    if len(sel)!=1:
        raise InputError("Select a sample and a separate impulse-reference visit as recorded on their original cards.")
    reference=sel[0]
    sample=right if left is reference else left
    pair_uniform(sample,reference)
    response,rx,ry=measured_impulse(reference,options)
    x,y=sample.coordinate(options)
    tx,ty=sample.coordinate(options,"check_")
    if (x,y)==(tx,ty):
        raise InputError("Use a separate native location to verify the known holdout lifetime.")
    known=value_range(options.get("known_holdout_lifetime_ns",3.22),"Known held-out film lifetime",.05,30)
    variation=value_range(options.get("holdout_tolerance_ns",.22),"Allowed held-out lifetime error",.01,6)
    estimate=one_position(sample,x,y,options,response,start=0)
    held=one_position(sample,tx,ty,options,response,start=0)
    checked=held["lifetime_ns"]
    error=abs(checked-known) if checked is not None else None
    accepted=bool(error is not None and error<=variation and estimate["lifetime_ns"] is not None)
    moment=float(np.dot(reference.midpoints,response))
    rows=[{"gate_ns":frame.clock.window,"observed_irf_fraction":rounded(value,7),"native_name":frame.source.metadata.original_name}
          for frame,value in zip(reference.frames,response,strict=True)]
    return {"statistics":{"corrected_lifetime_ns":estimate["lifetime_ns"],"known_holdout_lifetime_ns":known,
                          "held_lifetime_ns":checked,"holdout_abs_error_ns":rounded(error,7),
                          "held_reference_passed":accepted,"impulse_mean_delay_ns":rounded(moment,6)},
            "position_evidence":[estimate|{"purpose":"sample"},held|{"purpose":"held-out standard"},
                                 {"native_xy":reference.native_xy(rx,ry),"purpose":"separate impulse original"}],
            "original_impulse_bins":rows,"photon_trace":local_profile(sample,x,y,options,estimate,response),
            "eligibility":{"eligible":accepted},
            "legend":"The measured impulse is used in forward convolution and verified by an independent known-lifetime detector site."},sample.base(x,y)


def mixture(frames,options):
    sweep=Sweep.read(frames)
    low=value_range(options.get("first_lifetime_ns",.82),"First standard lifetime",.05,30)
    high=value_range(options.get("second_lifetime_ns",3.22),"Second standard lifetime",low,50)
    if high-low<.06:
        raise InputError("Use two distinct observed material standards.")
    gates=sweep.fit_window(options,0)
    window=DetectorWindow.read(sweep,options)
    x,y=sweep.coordinate(options)
    if not window.left<=x<window.right or not window.top<=y<window.bottom:
        raise InputError("Select a native point inside the component region.")
    templates=exponential(sweep.first,sweep.stop,[low,high])[:,gates]
    norm=np.linalg.norm(templates,axis=1)
    basis=templates/norm[:,None]
    if np.linalg.cond(basis)>150:
        raise InputError("These separately recorded gates cannot distinguish the supplied decay standards.")
    source=net_counts(sweep,options)[gates][:,window.sl[0],window.sl[1]]
    mat=source.reshape(len(basis[0]),-1)
    coeff=np.linalg.lstsq(basis.T,mat,rcond=None)[0]
    coefficients=np.maximum(coeff,0)
    major=np.argmin([np.sum((basis[j,:,None]*np.maximum(basis[j]@mat,0)-mat)**2,axis=0) for j in (0,1)],axis=0)
    clipped=np.any(coeff<0,axis=0)
    for stage in (0,1):
        side=clipped&(major==stage)
        coefficients[:,side]=0
        coefficients[stage,side]=np.maximum(basis[stage]@mat[:,side],0)
    shape=source.shape[1:]
    amplitudes=coefficients/norm[:,None]
    total=np.sum(amplitudes,axis=0)
    relative=np.linalg.norm((coefficients.T@basis).T-mat,axis=0)/np.maximum(np.linalg.norm(mat,axis=0),1)
    observed=sweep.supported[gates][:,window.sl[0],window.sl[1]].all(axis=0)
    limit=value_range(options.get("maximum_fit_residual",.2),"Allowed relative residual",.01,1)
    minimum=value_range(options.get("minimum_total_counts",35),"Minimum photons for a mixture",0,300000)
    allowed=observed.ravel()&(relative<=limit)&(total>=minimum)
    ratios=np.divide(amplitudes[0],total,out=np.full_like(total,np.nan),where=allowed)
    sample=np.ravel_multi_index((y-window.top,x-window.left),shape)
    report={"statistics":{"source_xy":sweep.native_xy(x,y),"first_standard_ns":low,"second_standard_ns":high,
                          "first_component_fraction":rounded(ratios[sample],6),
                          "second_component_fraction":rounded(1-ratios[sample],6),
                          "fit_residual":rounded(relative[sample],6),
                          "measured_mixture_sites":int(allowed.sum())},
            "eligibility":{"eligible":bool(allowed[sample])},
            "legend":"Two known decay responses are fit with nonnegative native amplitudes. Unexplained residual or lost original bins withhold component claims."}
    arrays={"main":window.spread(sweep,ratios.reshape(shape),np.nan),"support":window.spread(sweep,allowed.reshape(shape),False),
            "fit_residual":window.spread(sweep,relative.reshape(shape),np.nan)}
    return report,arrays


def lifetime_repeat(frames,options):
    initial,returning=split_visits(frames)
    x,y=initial.coordinate(options)
    a=one_position(initial,x,y,options)
    b=one_position(returning,x,y,options)
    difference=None
    if a["lifetime_ns"] is not None and b["lifetime_ns"] is not None:
        difference=b["lifetime_ns"]-a["lifetime_ns"]
    tolerance=value_range(options.get("maximum_lifetime_change_ns",.18),"Accepted lifetime change",.01,8)
    different=bool(difference is not None and abs(difference)>tolerance)
    return {"statistics":{"first_visit":initial.visit,"independent_visit":returning.visit,
                          "first_lifetime_ns":a["lifetime_ns"],"return_lifetime_ns":b["lifetime_ns"],
                          "lifetime_change_ns":rounded(difference,7),"within_tolerance":difference is not None and not different},
            "independent_native_fits":[a|{"visit":initial.visit},b|{"visit":returning.visit}],
            "eligibility":{"eligible":difference is not None},
            "legend":"Compare the two actual lifetime fits at the same native detector site. Each visit needs its own original gate support."},initial.base(x,y)
