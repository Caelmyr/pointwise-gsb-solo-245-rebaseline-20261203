"""Qualify native count response against independent detector calibration exposures."""

from dataclasses import dataclass

import numpy as np

from .clock import native_plane
from .receipts import read_receipt
from .values import InputError, rounded, value_range
from .visits import Sweep


@dataclass(frozen=True)
class MeasuredResponse:
    """Fitted count offset and gain on an unchanged native detector grid."""
    gain: np.ndarray
    offset: np.ndarray
    fitted_support: np.ndarray
    fitted_rows: int
    reference_span: tuple


def independent_levels(sweep):
    order=[]
    receipts=[]
    for entry in sweep.frames:
        native=native_plane(entry.source)
        stamp=read_receipt(native,entry.source.valid,entry.clock.bounds)
        if stamp is None:
            raise InputError("Each calibration image needs its own independently measured illumination receipt.")
        order.append(stamp.monitor_value)
        receipts.append(stamp)
    if len({entry.clock_serial for entry in receipts})!=1:
        raise InputError("The graded count sources must use the same independently recorded monitor calibration.")
    levels=np.asarray(order,dtype=float)
    if len(np.unique(levels))<4:
        raise InputError("A useful native response test requires at least four distinct measured illumination levels.")
    ordered=np.argsort(levels,kind="stable")
    return levels,ordered,tuple(receipts)


def aligned_widths(sweep):
    if not np.allclose(sweep.widths,sweep.widths[0],atol=1e-10):
        raise InputError("Keep physical gate width fixed while probing the response versus independent light.")


def fit_levels(levels,counts,support):
    span=float(np.ptp(levels))
    if span<=0:
        raise InputError("Actual fitting levels must have positive measured illumination separation.")
    qualified=support.all(axis=0)
    centre=float(levels.mean())
    centered=levels-centre
    slope=np.einsum("i,ijk->jk",centered,counts)/np.dot(centered,centered)
    intercept=counts.mean(axis=0)-slope*centre
    okay=qualified&np.isfinite(slope)&(slope>0)&np.isfinite(intercept)
    return MeasuredResponse(np.where(okay,slope,np.nan),np.where(okay,intercept,np.nan),okay,len(levels),
                            (float(levels.min()),float(levels.max())))


def summarize_transfer(sweep,windows,fit,failures,indices,checks):
    rows=[]
    for index in range(len(sweep.frames)):
        data=checks.get(index)
        record={**sweep.frames[index].payload(),"independent_monitor_dn":float(windows[index]),
                "used_to_fit":index in indices}
        if data is None:
            good=sweep.supported[index]&fit.fitted_support
            median=rounded(np.median(sweep.counts[index][good]),5) if good.any() else None
            record.update(measured_median_counts=median,valid_pixels=int(good.sum()))
        else:
            actual,deviation,allowed,alone=data
            record.update(validation_pixels=int(allowed.sum()),
                          physically_large_residual_pixels=int(alone.sum()),
                          median_abs_residual_counts=rounded(np.median(abs(deviation[allowed])),5) if allowed.any() else None,
                          aggregate_counts=rounded(np.median(actual[allowed]),5) if allowed.any() else None)
        rows.append(record)
    qualifying=int(np.count_nonzero(fit.fitted_support))
    return rows,qualifying,int(failures.sum())


def responsivity(frames,options):
    sweep=Sweep.read(frames)
    if sweep.frames[0].clock.role!=7:
        raise InputError("Use a detector calibration visit, as recorded by the source acquisition role.")
    aligned_widths(sweep)
    values,sequence,receipts=independent_levels(sweep)
    fit_indices=sequence[::2]
    if fit_indices[-1]!=sequence[-1]:
        fit_indices=np.append(fit_indices,sequence[-1])
    checked_indices=np.setdiff1d(sequence,fit_indices,assume_unique=True)
    if len(checked_indices)<1:
        raise InputError("The recorded graded experiment cannot hold out a separate measured irradiation.")
    fit=fit_levels(values[fit_indices],sweep.counts[fit_indices],sweep.supported[fit_indices])
    margin=value_range(options.get("max_holdout_residual_counts",65),"Allowed independent signed count deviation",1,30000)
    required=value_range(options.get("min_check_share",.9),"Minimum proportion of valid holdout sites",.05,1)

    passed=fit.fitted_support.copy()
    rejected=np.zeros(sweep.body_shape,dtype=bool)
    residual_max=np.zeros(sweep.body_shape,dtype=float)
    evidence={}
    for index in checked_indices:
        actual=sweep.counts[index]
        estimate=fit.offset+fit.gain*values[index]
        residual=actual-estimate
        seen=sweep.supported[index]&fit.fitted_support
        deviation=seen&(abs(residual)>margin)
        passed&=seen
        rejected|=deviation
        residual_max=np.maximum(residual_max,np.where(seen,abs(residual),0))
        evidence[index]=(actual,residual,seen,deviation)
    details,native_valid,native_outlier=summarize_transfer(sweep,values,fit,rejected,fit_indices,evidence)
    verified=passed&~rejected
    x,y=sweep.coordinate(options)
    present=int(verified.sum())
    eligibility=bool(verified[y,x]) and present/max(native_valid,1)>=required
    report={
        "statistics":{"native_xy":sweep.native_xy(x,y),"fit_irradiations":fit.fitted_rows,
                      "genuine_checked_irradiations":len(checked_indices),
                      "effective_linear_count_gain":rounded(fit.gain[y,x],7),
                      "estimated_dark_bias_counts":rounded(fit.offset[y,x],5),
                      "verified_detector_sites":present,"initially_fitted_sites":native_valid,
                      "independent_failed_sites":native_outlier,
                      "all_verified_site_share":rounded(present/max(native_valid,1),7)},
        "independent_monitor_clock":receipts[0].clock_serial,"photodiode_receipts":[stamp.public() for stamp in receipts],
        "native_count_response_rows":details,"eligibility":{"eligible":eligibility},
        "legend":"Native count gain and offset are estimated from graded independent monitor levels. Held-out originals verify the fitted response.",
    }
    arrays={"main":sweep.original(fit.gain,np.nan),"support":sweep.original(verified,False),
            "uncertain":sweep.original(rejected,False),"maximum_holdout_residual":sweep.original(np.where(passed,residual_max,np.nan),np.nan),
            "raw_count_offset":sweep.original(fit.offset,np.nan)}
    return report,arrays


def dark_structure(frames,options):
    sweep=Sweep.read(frames)
    if sweep.frames[0].clock.role!=1:
        raise InputError("Choose a separately recorded dark acquisition.")
    width=sweep.widths[:,None,None]
    rate=sweep.counts/width
    valid=sweep.supported
    needed=value_range(options.get("minimum_observed_share",.8),"Minimum share of recorded dark time gates",.1,1)
    limit=value_range(options.get("persistent_hot_above_counts_per_ns",16),"Hot site rate above healthy background",1,10000)
    dose=(width*valid).sum(axis=0)
    count=np.sum(np.where(valid,sweep.counts,0),axis=0)
    mean=np.divide(count,dose,out=np.full(sweep.body_shape,np.nan),where=dose>0)
    enough=valid.sum(axis=0)>=int(np.ceil(len(sweep.frames)*needed))
    if not enough.any():
        raise InputError("The source masks leave no detector location with enough measured dark gates.")
    median=float(np.nanmedian(mean[enough]))
    suspects=rate>=median+limit
    excursions=np.count_nonzero(suspects&valid,axis=0)
    nominal=valid.sum(axis=0)
    recurring=np.divide(excursions,nominal,out=np.zeros(sweep.body_shape,dtype=float),where=nominal>0)
    requested=value_range(options.get("minimum_hot_persistence",.6),"Minimum observed repetition share of high dark count",.15,1)
    hot=(recurring>=requested)&enough
    strip_floor=value_range(options.get("row_departure_counts_per_ns",7),"Dark row departure limit",.2,3000)
    row_medians=np.full(sweep.body_shape[0],np.nan)
    rows=[]
    for y in range(sweep.body_shape[0]):
        useful=enough[y]
        level=float(np.median(mean[y,useful])) if useful.any() else np.nan
        row_medians[y]=level
        rows.append({"raw_detector_row":y+sweep.bounds[1],"supported_sites":int(useful.sum()),
                     "persistent_hot_sites":int(hot[y].sum()),"native_dark_median_rate":rounded(level,6),
                     "median_departure_from_detector":rounded(level-median,6)})
    noisy_rows=np.isfinite(row_medians)&(abs(row_medians-median)>=strip_floor)
    flagged=np.broadcast_to(noisy_rows[:,None],mean.shape)&enough
    xs,ys=sweep.coordinate(options)
    report={"statistics":{"native_xy":sweep.native_xy(xs,ys),"original_dark_gates":len(sweep.frames),
                          "retained_dark_sites":int(enough.sum()),"persistent_hot_sites":int(hot.sum()),
                          "detector_dark_median_counts_per_ns":rounded(median,6),"abnormal_native_rows":int(noisy_rows.sum()),
                          "selected_original_mean_count_rate":rounded(mean[ys,xs],6) if enough[ys,xs] else None},
            "native_dark_rows":rows,"eligibility":{"eligible":bool(enough[ys,xs])},
            "legend":"Physical exposure duration and native masks determine rate. Single noisy gates are distinguished from persistent excess and row offsets."}
    return report,{"main":sweep.original(mean,np.nan),"support":sweep.original(enough,False),
                   "warm":sweep.original(hot,False),"uncertain":sweep.original(flagged,False),
                   "gate_excursion_fraction":sweep.original(recurring,np.nan)}


def compare_photodiode(frames,options):
    sweep=Sweep.read(frames)
    levels,ordered,receipts=independent_levels(sweep)
    aligned_widths(sweep)
    xmin,ymin,xmax,ymax=sweep.bounds
    x0=int(value_range(options.get("left_px",xmin),"First comparison column",xmin,xmax-1))-xmin
    x1=int(value_range(options.get("right_px",xmax),"Column after comparison span",xmin+x0+1,xmax))-xmin
    area=np.s_[:,x0:x1]
    estimates=[]
    for position in ordered:
        sample=sweep.counts[position][area]
        supported=sweep.supported[position][area]
        count=int(supported.sum())
        estimates.append(receipts[position].public()|sweep.frames[position].payload()|
                         {"native_mean_count":rounded(np.mean(sample[supported]),6) if count else None,
                          "supported_detector_sites":count})
    gray=np.where(sweep.supported,sweep.counts,np.nan)
    stack=np.isfinite(gray).all(axis=0)
    spread=np.ptp(np.where(sweep.supported,sweep.counts,0),axis=0)
    return {"statistics":{"independently_measured_levels":len(np.unique(levels)),"common_native_sites":int(stack.sum()),
                          "illumination_minimum_monitor_counts":round(float(levels.min()),5),
                          "illumination_maximum_monitor_counts":round(float(levels.max()),5)},
            "independent_light_and_detector_readings":estimates,
            "eligibility":{"eligible":bool(stack.any())},
            "legend":"The photodiode series comes from the independent hardware footer, and remains separate from the observed detector counts."}, \
           {"main":sweep.original(spread.astype(float),np.nan),"support":sweep.original(stack,False)}


def repeated_transfer(frames,options):
    from .visits import split_visits

    left,right=split_visits(frames)
    for sweep in (left,right):
        if sweep.frames[0].clock.role!=7:
            raise InputError("The transfer repeat requires two independently coded detector calibration visits.")
        aligned_widths(sweep)
    fit_results=[]
    shared={}
    for sweep in (left,right):
        levels,order,stamps=independent_levels(sweep)
        if len(np.unique(levels))!=len(levels):
            raise InputError("Each transfer repeat must retain one original per independently measured level.")
        shared[sweep.visit]={float(level):index for index,level in enumerate(levels)}
        fit_results.append((levels,order,stamps))
    intersection=sorted(set(shared[left.visit])&set(shared[right.visit]))
    if len(intersection)<4:
        raise InputError("The two native visits need four independently measured light levels in common.")
    chosen=np.asarray(intersection)
    a,b=[np.array([shared[sweep.visit][level] for level in intersection]) for sweep in (left,right)]
    originals=(fit_levels(chosen,left.counts[a],left.supported[a]),
               fit_levels(chosen,right.counts[b],right.supported[b]))
    old,new=originals
    overlap=old.fitted_support&new.fitted_support
    if not overlap.any():
        raise InputError("No native detector site supports all of the common irradiations.")
    difference=new.gain-old.gain
    relative=np.divide(difference,old.gain,out=np.full(left.body_shape,np.nan),where=overlap)
    affected=overlap&(abs(relative)>value_range(options.get("maximum_relative_gain_change",.10),
                                               "Allowed gain movement between independent calibrations",.003,5))
    x,y=left.coordinate(options)
    history=[]
    for measured,ai,bi in zip(chosen,a,b,strict=True):
        comparable=left.supported[ai]&right.supported[bi]&overlap
        uniform=right.counts[bi]-left.counts[ai]
        history.append({
            "native_monitor_level":float(measured),"comparable_sites":int(comparable.sum()),
            "left_original":left.frames[ai].payload(),"right_original":right.frames[bi].payload(),
            "signed_median_repeat_move_counts":rounded(np.median(uniform[comparable]),6) if comparable.any() else None,
        })
    own=bool(overlap[y,x])
    qualified=own and not bool(affected[y,x])
    return {
        "statistics":{"native_xy":left.native_xy(x,y),"starting_visit":left.visit,"independent_visit":right.visit,
                      "comparable_monitor_levels":len(intersection),"both_visits_supported_sites":int(overlap.sum()),
                      "gain_drift_native_sites":int(affected.sum()),"gain_at_start":rounded(old.gain[y,x],8),
                      "gain_after_repeat":rounded(new.gain[y,x],8),"selected_relative_gain_movement":rounded(relative[y,x],8)},
        "repeated_original_level_pairs":history,"eligibility":{"eligible":qualified},
        "legend":"Only independently reported matching irradiations establish the common native response on both detector visits.",
    },{
        "main":left.original(relative,np.nan),"support":left.original(overlap,False),
        "uncertain":left.original(affected,False),"starting_gain":left.original(old.gain,np.nan),
        "return_gain":left.original(new.gain,np.nan),
    }


def counting_range(frame,options):
    from .clock import Exposure

    exposure=Exposure.read(frame)
    x0,y0,x1,y1=exposure.clock.bounds
    native=exposure.counts
    masked=frame.valid[y0:y1,x0:x1]
    observed=masked&(native<65535)
    saturated=masked&(native==65535)
    lower=int(value_range(options.get("min_count_dn",5),"Reported minimum working DN",0,65534))
    upper=int(value_range(options.get("max_count_dn",62000),"Reported upper working DN",lower+1,65534))
    requested=[int(value) for value in (0,lower,upper,65535)]
    level_rows=[]
    for label,marks in (
        ("Below working interval",observed&(native<lower)),
        ("Working interval",observed&(native>=lower)&(native<=upper)),
        ("Above working interval",observed&(native>upper)),
        ("Full-scale saturation",saturated),
        ("Independent mask missing",~masked),
    ):
        count=int(marks.sum())
        level_rows.append({"native_status":label,"sites":count,
                           "median_observed_count":rounded(np.median(native[marks]),5) if count and label!="Independent mask missing" else None})
    native_window=np.s_[y0:y1,x0:x1]
    map=np.full(frame.shape,np.nan)
    okay=np.zeros(frame.shape,dtype=bool)
    cap=np.zeros(frame.shape,dtype=bool)
    map[native_window]=np.where(observed,native,np.nan)
    okay[native_window]=observed
    cap[native_window]=saturated
    return {"statistics":{"native_measured_sites":int(observed.sum()),"full_scale_sites":int(saturated.sum()),
                          "unread_sites":int((~masked).sum()),"min_reported_count":lower,"max_reported_count":upper,
                          "analogue_adc_limit":requested[-1]},
            "native_adc_categories":level_rows,
            "eligibility":{"eligible":bool(observed.any())},
            "legend":"Physical ADC saturation and its independent coverage mask remain separate from display contrast."}, \
           {"main":map,"support":okay,"clipping":cap}
